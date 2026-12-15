# A Study of a Keyword Extraction Method Using TF-IDF in a Data Collection System and a Dynamic Data Link Graph Generation Method Based on It

Ruoxi Tang^a^, Jianhua Lu^a,\*^, Mengyao Fan^b^, Zhiwei Qin^a^

^a^ School of Computer Science and Engineering, Qinling University of Information Technology, Hanzhong 723000, China\
^b^ Data Services Department, Hanyuan Industrial Information Service Co., Ltd., Xi'an 710075, China

\* Corresponding author. E-mail address: lujianhua@qinlingit.edu.cn (J. Lu).

**Teaching example: the authors, institutions, dataset and results in this paper are fictional.**

## Abstract

A data collection system that gathers text from many sources keeps each item as an isolated record unless something connects it to the rest of the collection. This paper studies keyword extraction with TF-IDF in the multi-source collection system of an industrial information service company in Shaanxi, which collects government notices, news, enterprise announcements, journal and patent abstracts and WeChat articles from 36 sources, and builds on the keywords a dynamic data link graph for storing, searching and managing the items. Each item receives ten keyword points selected by a field-weighted TF-IDF with a sublinear term frequency and a source factor that suppresses template text, recognized as terms that are both frequent in one source and concentrated in it. A keyword-point relation model connects items through shared keyword points and keyword points through the normalized pointwise mutual information of their co-occurrence. The graph is generated incrementally: a new item is linked to related items found through the recent postings of its keyword points, checked for near-duplication and placed in the storage partition of its keyword community, and at the end of each day only the items whose keyword set a drift of the inverse document frequency can change are re-examined. On 15 calibrated replays of 18 months of collection, about 95,700 items each, the extractor reached a precision of 0.819 at ten keywords against 0.721 for plain TF-IDF and cut template words from 3.6% to 0.8% of the keywords. The lazy refresh re-examined 90 items per day and kept 97.4% of the keyword sets equal to a full recomputation, against 88.4% without refresh. The links reached an nDCG@10 of 0.988 for related items, computed from keyword postings that number 11.6% of the postings of the full-text index, graph search with association expansion raised the R-precision of topic queries from 0.898 for BM25 to 0.981, the duplicate check found 96.7% of the reposts with a precision of 1.000, and placement by keyword community cut the storage blocks read for related items by 38%. A day of updates took 0.29 s against 65.4 s for a full rebuild. The results indicate that TF-IDF keyword points, maintained incrementally, give a collection system a graph for linking, deduplication, placement and search that a small team can run without neural models.

*Keywords:* Data collection system; TF-IDF; Keyword extraction; Keyword co-occurrence; Dynamic graph; Incremental maintenance; Near-duplicate detection; Information retrieval

## 1. Introduction

Data collection systems have become ordinary infrastructure in Chinese organizations that serve analysts. They gather items from websites, interfaces and files, keep them for months or years, and let users search them. The engineering of such systems is usually discussed in terms of access, that is, protocols, adapters, concurrency and storage for heterogeneous sources. Guo et al. [1] describe an access-management framework for multi-source heterogeneous data in the power Internet of Things, with cloud, pipe, edge and terminal parts and dedicated techniques for multi-protocol access and heterogeneous storage, and Zhang et al. [2] built a monitoring system on a distributed crawler with a Bloom filter that removes repeated URLs. Once the items are stored, however, most of their value lies in the relations between them: which notice a news report refers to, which reports are copies of one another, which items concern the same event or the same technology. A collection system that stores items only in arrival order, searches them only by exact words and leaves the relations to its users is a large archive rather than a source of information.

Keywords are the cheapest way to connect items. Term weighting by term frequency and inverse document frequency (TF-IDF) [3] remains the default way of finding them in Chinese systems, where a segmenter such as jieba [4] or N-LTP [5] splits the text into words and a TF-IDF ranking picks the most characteristic ones. Recent Chinese work keeps refining the weighting. Wang [6] adds a title weight and word-embedding semantics for network news, Jiang et al. [7] correct the inverse document frequency of unbalanced collections, and Zhu et al. [8] compute it over time windows to find hot topics. Extractors built on pre-trained language models, such as SIFRank [9], MDERank [10] and PromptRank [11], each reported the best results of their time on public benchmarks, a line of work surveyed by Song et al. [12]. Graph-based retrieval-augmented generation [13] indexes collections as graphs, and LightRAG [14] builds such a graph of entities and relations with a large language model. Both approaches need model inference for every item, and again for every item whose keywords must later be revised, which means a GPU service and its upkeep; a collection system run on ordinary servers by two or three engineers may prefer a method whose every step can be inspected and recomputed cheaply.

Using TF-IDF inside a collection system raises problems that benchmark studies of keyword extraction do not meet. First, the items come from many sources, and the page templates of a source, such as its name, its editorial line or its sharing prompts, leak into the extracted text. Such words are rare in the collection as a whole, so TF-IDF gives them a high weight. Second, the collection grows every day, and the inverse document frequency of a term changes as it grows. Keywords computed when an item arrived become inconsistent with those of later items, while recomputing all of them every night costs time in proportion to the size of the collection. Third, keywords alone do not store, search or manage anything. They have to be turned into a structure that links related items, merges reposts, places related items together on disk and answers searches, and that structure has to change as items arrive.

This paper addresses these problems in the collection system of an industrial information service company. We extract a small set of keyword points from every item with a TF-IDF that weights the fields of the item, dampens repeated words and suppresses template text, relate items through these keyword points, and maintain the resulting graph incrementally, refreshing only the keyword sets that the drift of the inverse document frequency can change. The main contributions of this paper are summarized as follows.

(1) A TF-IDF keyword extraction method for multi-source collected data, with field weights, a sublinear term frequency and a source factor that identifies template terms by their coverage of and concentration in one source, and a keyword-point relation model that connects data items through shared keyword points and keyword points through the normalized pointwise mutual information of their co-occurrence.

(2) A method to generate a dynamic data link graph from this model, in which each new item is linked to related items through the recent postings of its keyword points, checked for near-duplication, placed in the storage partition of its keyword community and made searchable, and in which a boundary test limits the daily refresh of keyword sets to the items whose keyword set the drift of the inverse document frequency can change.

(3) An implementation of the data collection system with the proposed method, and an evaluation on calibrated replays of 18 months of collection that covers keyword extraction, related-item discovery, maintenance cost, search, deduplication, storage placement and topic management, with an ablation and a sensitivity study.

The remainder of the paper is organized as follows. Section 2 reviews related work. Section 3 describes the collection system and analyses its problems. Section 4 presents the keyword extraction method and the relation model, and Section 5 the generation of the dynamic data link graph. Section 6 describes the implementation. Section 7 reports the experiments, Section 8 discusses the results and their limitations, and Section 9 concludes the paper.

## 2. Related work

### 2.1 TF-IDF and keyword extraction

Salton and Buckley [3] compared term-weighting schemes built from a term-frequency component, a collection-frequency component and a length normalization, and established length-normalized TF-IDF as the baseline that richer representations have to beat. The probabilistic relevance framework of Robertson and Zaragoza [15] derives BM25, which saturates the term frequency and normalizes by document length, and BM25F, which weights the fields of a document. TextRank [16] links words that co-occur within a window and ranks them with PageRank; on 500 Inspec abstracts its best setting, a window of two words, reached an F-measure of 36.2%. Embedding-based methods compare candidate phrases with the document in the space of a pre-trained model. SIFRank [9] combines sentence embeddings with ELMo, MDERank [10] ranks candidates by how much masking them changes the document embedding and gained 1.80 points of F1@15 on average over the previous best unsupervised method, and PromptRank [11] scores candidates by the probability that a T5 decoder generates them in a prompt. Song et al. [12] survey these methods and separate statistical, topic-based and graph-based estimators from embedding-based ones.

Chinese studies of TF-IDF itself work on the components of the weight. Wang [6] weights terms in news titles more heavily and combines TF-IDF with Word2vec semantics, reaching an F-measure of 75.59% with five keywords on ACE2005. Jiang et al. [7] modify the inverse document frequency with the variance of document frequencies so that unbalanced collections of internet media reports are weighted more evenly. The common Chinese segmenters, jieba [4] and N-LTP [5], whose multi-task model reaches a segmentation F1 of 97.50 over ten corpora, supply the words, and jieba also offers TF-IDF keyword extraction with a replaceable IDF table. None of these studies treats the templates of many sources or the growth of the collection.

### 2.2 Keyword graphs and text graphs

Graphs over words and documents are well established. TextGCN [17] builds a heterogeneous graph for a whole corpus, with document–word edges weighted by TF-IDF and word–word edges by pointwise mutual information over sliding windows, and classifies documents with a graph convolutional network. TextING [18] builds a separate graph for each document so that new documents can be embedded without rebuilding a corpus graph. Deng et al. [19] analyse a keyword co-occurrence network of 5,037 keywords and 218,350 weighted edges from 84,725 statistics papers and find ten overlapping communities. Graph-based retrieval-augmented generation organizes a collection as a graph for retrieval, in three stages of indexing, retrieval and generation [13]; LightRAG [14] extracts entities and relations with a large language model, matches query keywords against them at a specific and a thematic level, and updates its graph by taking the union with the graph of a new document. The relation model of this paper has the structure of the TextGCN graph, but it keeps only a few keyword points per item, derives the relations between items rather than learning them, and is maintained as the collection grows. Compared with LightRAG it replaces model calls by TF-IDF, which also makes the refresh of old items affordable.

### 2.3 Dynamic graph storage and maintenance

Systems for graphs that change continuously organize adjacency for fast appends and scans: LiveGraph [20] keeps each adjacency list as an append-at-tail log in a contiguous block, which made its scans more than 29 times faster than a linked list, and ByteGraph [21] serves graphs of tens of billions of vertices with B-tree-like edge trees. Communities in a graph are often found by label propagation [22], in which each node repeatedly adopts the label most common among its neighbours, which takes near-linear time; DyLPA [23] extends it to evolving networks with a local and a global propagation step and decaying weights. For text streams, Zhu et al. [8] compute the inverse document frequency over consecutive time windows and add user attention to detect hot topics in news. The graph of this paper is small enough for a relational database and an in-memory index, so its contribution lies less in storage structures than in deciding which parts of the graph must change when an item arrives or when the statistics drift.

### 2.4 Deduplication, search and management in collection systems

Collected text contains many copies. Manku et al. [24] showed that 64-bit SimHash fingerprints with a Hamming distance of at most three detect near-duplicates in a crawl of eight billion pages, and Zhao et al. [25] improved SimHash for multi-source power-grid data by weighting keywords with part of speech, TF-IDF, word length and span before fingerprinting. For search, BM25 [15] remains the standard ranking of full-text indexes. MetaSciX [26] manages the metadata of scientific computing data with a learned index that is fine-tuned when a statistical test detects drift and with a retrieval that fuses sparse, dense and knowledge-graph signals, raising Recall@10 by at least 8.1% over the best single retriever. These works treat deduplication, search and the drift of statistics separately and at the level of fingerprints, indexes and metadata. What is missing is a single structure, derived from the keywords of the collected items, that serves all of them and stays consistent with the corpus statistics as the collection grows. This paper proposes such a structure and evaluates each of its uses.

## 3. The data collection system and problem analysis

### 3.1 The collection system

Hanyuan Industrial Information Service Co., Ltd. writes industry briefings for local governments, industrial parks and enterprises in Shaanxi. Its collection system gathers text items from 36 sources: 8 government portals, 10 news websites, 6 enterprise announcement channels, 4 journal-abstract feeds, 4 patent-abstract feeds and 4 WeChat official accounts. Crawler adapters and feed connectors extract the title, the body and, where present, the subject words of a notice or the author keywords of an abstract, and the system stores each item with its source and time. In the replays calibrated on its logs (Section 7.1), about 199 items arrive on a working day and fewer at weekends. The analysts follow 16 industry topics, from new energy vehicles, photovoltaics and integrated circuits to the low-altitude economy and data elements, each divided into four subtopics.

Before this work the system stored the items in arrival order with a BM25 full-text index, showed keywords from the TF-IDF extractor of jieba with its general IDF table, left related items to the analysts' searches and recognized reposts only by identical URLs or text hashes. A trial with a nightly recomputation of the IDF grew with the collection and changed the keywords of unchanged items from one day to the next.

### 3.2 Problem analysis

Four problems follow from this design. They are quantified here on the replays of Section 7.

*Template text.* Crawler templates are written per source and break when a site changes its layout, so text that belongs to the page rather than to the item, such as the name of the newspaper, the general office of a department, the investor hotline of a company or the submission mailbox of a WeChat account, ends up in the body of 77.2% of the items, together with wording shared by all sources of a type, such as the sharing prompts of WeChat accounts or the fixed headings of patent abstracts. Because the phrases of one source occur in no other, their inverse document frequency is high, and template words made up 3.6% of the top ten keywords of plain TF-IDF.

*Reposts.* News websites and WeChat accounts repost items of other sources with their own templates, small edits and sometimes truncation. Reposts were 17.0% of the items, about 16,241 per stream, and an exact hash of the body recognized only 7 of them.

*Drift.* The collection grows every day, its daily volume rises by about 25% between the first and the last month of the replays, and the topics move with policy and markets: the low-altitude economy, almost absent in January 2025, became one of the larger topics within half a year. Keyword sets computed when the items arrived therefore drift away from those that the current statistics would give. At the end of the replays 11.6% of them differed from a recomputation with the final statistics. Recomputing every keyword set took 4.5 s on the full collection, and rebuilding the keyword points and links 65.4 s, both growing with the collection.

*Isolated records.* Without links, related items are found only by searching, and storage in arrival order scatters them. Fetching an item and ten related items read 10.2 blocks of 32 items on average, almost one block per item.

Hence five requirements: keywords that describe the content of an item, not its source (R1); relations created when an item arrives, without rebuilding (R2); consistency with the current statistics at a daily cost that grows much more slowly than the collection (R3); one structure for storage, search, deduplication and topic management (R4); and CPU servers, a standard database and a small team (R5).

## 4. TF-IDF keyword extraction and the keyword-point relation model

### 4.1 Data items and preprocessing

A data item $d$ has a source $s_d$, an arrival time $\tau_d$ and up to three text fields: the title, the body and the tags, the last being the subject words of government notices and the author keywords of journal abstracts. The text is segmented with jieba [4] using a custom dictionary of the industry terms, place names and company names in the analysts' taxonomy. Part-of-speech filtering keeps nouns, verbal nouns, place and organization names, other proper nouns and English terms, and removes person names and numbers, because the analysts' categories concern industries and technologies rather than people. Stop words are removed. Synonyms and abbreviations such as 新能源汽车 and 新能源车 (new energy vehicle, NEV) are not merged by a dictionary; Section 4.4 relates them through their co-occurrence instead. The result is a sequence of words for each field.

### 4.2 Field-weighted, source-aware TF-IDF

Words in the title and in the tags say more about the content of an item than words in the body, so the frequency of a term $t$ in item $d$ is counted with field weights:
$$x(t,d)=\sum_{f\in\{\mathrm{title},\,\mathrm{tags},\,\mathrm{body}\}}\alpha_f\,c_f(t,d),\qquad(1)$$
where $c_f(t,d)$ is the number of occurrences of $t$ in field $f$, with $\alpha_{\mathrm{title}}=\alpha_{\mathrm{tags}}=3$ and $\alpha_{\mathrm{body}}=1$. A word repeated many times in a long body should not outweigh a word that appears once in the title, so the term frequency is sublinear,
$$\mathrm{tf}(t,d)=1+\ln x(t,d),\qquad(2)$$
and the inverse document frequency is computed over the $N$ items collected so far, with the usual smoothing,
$$\mathrm{idf}(t)=\ln\frac{N+1}{\mathrm{df}(t)+1}+1,\qquad(3)$$
where $\mathrm{df}(t)$ is the number of items that contain $t$.

The source factor deals with template text. A template term of source $s$ is frequent among the items of $s$ and rare among the items of other sources. We measure the first property by the coverage $\gamma_s(t)=\mathrm{df}_s(t)/N_s$, where $N_s$ is the number of items of $s$ and $\mathrm{df}_s(t)$ the number of them that contain $t$, and the second by the concentration $\rho_s(t)=\mathrm{df}_s(t)/\mathrm{df}(t)$, the share of the items containing $t$ that come from $s$. The factor is
$$b_s(t)=1-\rho_s(t)^2\,\min\!\left(1,\ \frac{\gamma_s(t)}{\theta_b}\right),\qquad(4)$$
with $\theta_b=0.3$, and $b_s(t)=1$ while a source has fewer than 50 items. A term that occurs in at least 30% of the items of a source and nowhere else receives $b_s(t)=0$. A topical term keeps most of its weight even in a source that specializes in its topic, because other sources use it too and the square of its concentration is small. In the replays the most common topical term of each source had a coverage of up to 0.68 but a concentration of at most 0.27, so that its factor never fell below 0.93, while the median factor of the template terms was 0.00. Template words shared by all sources of one type, such as 责任编辑 (editor in charge) on news websites, are not concentrated in any one source, so the factor does not touch them. For the many news items Eq. (3) gives them a low weight, but in the smaller types, enterprise announcements and journal and patent abstracts, they keep an IDF close to that of topical terms and make up most of the template words that remain (Section 7.2). The score of term $t$ in item $d$ is
$$s(t,d)=\mathrm{tf}(t,d)\cdot\mathrm{idf}(t)\cdot b_{s_d}(t).\qquad(5)$$

### 4.3 Keyword points

The $K$ terms with the highest scores form the keyword points of the item,
$$K_d=\underset{T\subseteq\mathcal{T}_d,\ |T|=K}{\arg\max}\ \sum_{t\in T}s(t,d),\qquad w(t,d)=\frac{s(t,d)}{\sqrt{\sum_{u\in K_d}s(u,d)^2}}\quad (t\in K_d),\qquad(6)$$
where $\mathcal{T}_d$ is the set of terms of $d$ and $K=10$; terms whose score is zero, such as template terms with $b_s(t)=0$, are never selected, so an item can have fewer than $K$ keyword points. The weights give each item a keyword vector $\mathbf{w}_d$ of unit length with $K$ non-zero entries. The extractor also records the score $s_K(d)$ of the weakest keyword point and the score $s_{K+1}(d)$ of the strongest term outside $K_d$, which the refresh of Section 5.3 uses. Listing 1 shows the extractor, which keeps the statistics $N$, $\mathrm{df}$, $N_s$ and $\mathrm{df}_s$ incrementally, so that an item is scored with the statistics of the collection at its arrival; the graph engine also stores the two boundary scores with each item.

**Listing 1.** Field-weighted, source-aware TF-IDF keyword points.

```python
import math
from collections import Counter, defaultdict

FIELD_WEIGHT = {"title": 3.0, "tags": 3.0, "body": 1.0}     # alpha_f of Eq. (1)


class KeywordExtractor:
    """Field-weighted, source-aware TF-IDF keyword points, Eqs. (1)-(6)."""

    def __init__(self, k=10, theta_b=0.3, min_src=50):
        self.k, self.theta_b, self.min_src = k, theta_b, min_src
        self.n = 0                              # N, items seen
        self.df = Counter()                     # df(t)
        self.n_src = Counter()                  # N_s
        self.df_src = defaultdict(Counter)      # df_s(t)

    @staticmethod
    def counts(fields):
        """Eq. (1): weighted counts x(t,d) of the segmented fields of an item."""
        x = Counter()
        for field, words in fields.items():
            for w in words:
                x[w] += FIELD_WEIGHT[field]
        return x

    def add(self, fields, src):
        """Update the corpus statistics with a new item; returns x(t,d)."""
        x = self.counts(fields)
        self.n += 1
        self.n_src[src] += 1
        for t in x:
            self.df[t] += 1
            self.df_src[src][t] += 1
        return x

    def source_factor(self, t, src):
        """Eq. (4): a template term is frequent in one source and rare elsewhere."""
        ns = self.n_src[src]
        if ns < self.min_src:
            return 1.0
        dfs = self.df_src[src][t]
        cov, rho = dfs / ns, dfs / max(self.df[t], 1)
        return 1.0 - rho ** 2 * min(1.0, cov / self.theta_b)

    def scores(self, x, src):
        """Eqs. (2), (3) and (5)."""
        s = {}
        for t, xt in x.items():
            tf = 1.0 + math.log(xt)
            idf = math.log((self.n + 1) / (self.df[t] + 1)) + 1.0
            s[t] = tf * idf * self.source_factor(t, src)
        return s

    def keywords(self, x, src):
        """Eq. (6): the K keyword points of an item with unit-length weights."""
        ranked = sorted(self.scores(x, src).items(), key=lambda kv: (-kv[1], kv[0]))
        top = [(t, v) for t, v in ranked[: self.k] if v > 0]
        norm = math.sqrt(sum(v * v for _, v in top)) or 1.0
        return {t: v / norm for t, v in top}
```

### 4.4 The keyword-point relation model

The relation model connects the collection through its keyword points (Fig. 1). It has three kinds of relation. A data item is related to its keyword points with the weights $w(t,d)$ of Eq. (6). Two keyword points are related when they are keyword points of the same items more often than chance. Two data items are related through the keyword points they share and, more weakly, through keyword points that are related to each other.

![](figures/fig1_relation_model.png)

Fig. 1. The keyword-point relation model. Data items are connected to their keyword points with the weights of Eq. (6); keyword points are associated by Eq. (7); data links follow from Eq. (8). The template term of item d1 is kept out by the source factor of Eq. (4).

Let $n(t)$ be the number of items with $t$ among their keyword points and $n(t,u)$ the number with both $t$ and $u$. The association of two keyword points is their normalized pointwise mutual information,
$$a(t,u)=\frac{\ln\dfrac{n(t,u)\,N}{n(t)\,n(u)}}{-\ln\dfrac{n(t,u)}{N}},\qquad(7)$$
which lies between $-1$ and $1$ and does not favour frequent points as raw counts do. It is kept only when $n(t,u)\ge c_{\min}=3$ and $a(t,u)\ge\theta_a=0.2$, and for each keyword point only the $n_A=8$ strongest associations are kept. They form a sparse matrix $\mathbf{A}$ whose row $t$ holds the associations kept for $t$. Because the counts are taken over keyword points rather than over all words, the associations link the terms that characterize items together, such as a company and the place of its project, or a full name and its abbreviation, which items often give together.

The relation of item $i$ to item $j$ is
$$r_\mu(i,j)=\frac{(\mathbf{w}_i+\mu\,\mathbf{A}^{\top}\mathbf{w}_i)^{\top}\mathbf{w}_j}{\lVert\mathbf{w}_i+\mu\,\mathbf{A}^{\top}\mathbf{w}_i\rVert},\qquad(8)$$
where the expansion $\mu\mathbf{A}^{\top}\mathbf{w}_i$ is pruned to its $n_E=10$ largest entries outside $K_i$. With $\mu=0$ the relation is the cosine of the two keyword vectors, a sum over the keyword points the items share. With $\mu>0$ it also counts paths through associated keyword points, so that items that use associated but different terms become related. The two settings serve different purposes. Links between items should connect items that concern the same matter, and the dynamic graph uses $\mu_L=0$. Queries are short and benefit from expansion, and search uses $\mu_Q=0.5$ (Section 5.6). The choice of $\mu_L$ was made on a development stream and is examined in Section 7.8.

The model is small. An item has about 86.6 distinct terms after preprocessing but only $K=10$ keyword points, so the data–keyword edges number about 11.6% of the postings of a full-text index, and relating a new item to the collection requires only the postings of its keyword points. The structure resembles the corpus graph of TextGCN [17], with TF-IDF weights between documents and words and mutual information between words, but only a few keyword points per item enter it, the relations between items are derived rather than learned, and the graph is maintained as the collection grows.

## 5. Dynamic data link graph generation

### 5.1 Structure of the graph

At time $\tau$ the dynamic data link graph is $G_\tau=(V_D\cup V_K,\ E_{DK}\cup E_{KK}\cup E_{DD})$, with the data items $V_D$ collected so far, the keyword points $V_K$, the data–keyword edges $E_{DK}$, the keyword associations $E_{KK}$ and the data links $E_{DD}$. A data item carries its source, time, storage partition, duplicate reference and the scores $s_K(d)$ and $s_{K+1}(d)$. A keyword point carries its counts $n(t)$ and $\mathrm{df}(t)$, its reference IDF $\mathrm{idf}_{\mathrm{ref}}(t)$ and its community label. The edges $E_{DK}$ are kept as a postings list for each keyword point, holding (item, weight) pairs in arrival order, so that the most recent items of a keyword point are at its tail, as in the edge log of LiveGraph [20]. The associations are not stored as edges but computed from the counts $n(t,u)$ when needed and cached for a day. Each item stores up to $L_{\max}$ links in a directed list: its own $L$ strongest at insertion, and links from later items, which replace its weakest link when the list is full. The system also keeps the postings of all terms with their counts per field, the full-text index, from which BM25 reads its term frequencies and the refresh derives $\mathrm{tf}(t,d)$.

### 5.2 Insertion and linking

When item $d$ arrives, the statistics are updated, its keyword points are extracted by Eq. (6), and its candidates are collected from the postings of its keyword points:
$$C(d)=\bigcup_{t\in K_d}\mathrm{last}_P\big(\mathrm{postings}(t)\big),\qquad \mathcal{L}(d)=\mathrm{top}_L\{\,j\in C(d):\ r_{\mu_L}(d,j)\ge\theta_r\,\},\qquad(9)$$
with $P=400$ recent postings per keyword point, $L=10$ and $\theta_r=0.2$. Once the collection holds more than 2,000 items, a keyword point that appears in more than 5% of the keyword sets is scanned over its last 50 postings only. Since $\mu_L=0$, the relation is accumulated from the weights in the postings scanned; a candidate outside the window of one of the shared keyword points receives only the contributions of the others, an approximation that favours recent items. The new item stores its links, and each linked older item accepts the link if it has fewer than $L_{\max}=20$ links or the new link is stronger than its weakest one, which it then drops. The cap on postings bounds the cost of an insertion and favours recent items, which is where reposts and items about the same event are found. Items about the same subtopic that are older than the window are still reached through rarer keyword points, whose postings lists are short. Fig. 2(a) shows the steps, Listing 2 the insertion without the shorter window for frequent keyword points, and Algorithm 1 the whole procedure.

**Listing 2.** Insertion of an item: keyword postings, co-occurrence counts and links.

```python
class KeywordPointGraph:
    """Keyword postings, co-occurrence counts for Eq. (7) and data links, Eq. (9)."""

    def __init__(self, P=400, L=10, L_max=20, theta_r=0.2):
        self.P, self.L, self.L_max, self.theta_r = P, L, L_max, theta_r
        self.post = defaultdict(list)           # t -> [(item, w(t, item))]
        self.kf = Counter()                     # n(t)
        self.co = Counter()                     # n(t,u), keys with t < u
        self.links = {}                         # item -> {item: r}
        self.n = 0

    def insert(self, d, kw):
        """Add item d with keyword points kw = {t: w(t,d)}; return its relations."""
        r = Counter()
        for t, w in kw.items():                 # Eq. (8), mu_L = 0, over Eq. (9)
            for j, wj in self.post[t][-self.P:]:
                r[j] += w * wj
        self.n += 1
        for t, w in kw.items():
            self.post[t].append((d, w))
            self.kf[t] += 1
        ts = sorted(kw)
        for i, t in enumerate(ts):
            for u in ts[i + 1:]:
                self.co[t, u] += 1
        self.links[d] = {}
        best = sorted(((v, j) for j, v in r.items() if v >= self.theta_r), reverse=True)
        for v, j in best[: self.L]:
            self.links[d][j] = v
            lj = self.links[j]                  # the older item keeps <= L_max links
            if len(lj) < self.L_max:
                lj[d] = v
            else:
                weakest = min(lj, key=lj.get)
                if lj[weakest] < v:
                    del lj[weakest]
                    lj[d] = v
        return r


def is_duplicate(r0, body_d, body_j, theta_dup=0.8, theta_j=0.7):
    """Eq. (12): direct relation of the best candidate, then template-free words."""
    inter = len(body_d & body_j)
    return r0 >= theta_dup and inter / max(1, len(body_d | body_j)) >= theta_j
```

```
Algorithm 1. Generation of the dynamic data link graph
Input:  items in arrival order; parameters K, P, L, L_max, theta_r, eps, theta_dup, theta_J
Output: keyword points and postings, co-occurrence counts, links, duplicates, partitions
1:  for each item d arriving on day tau:
2:      segment the fields of d; compute the weighted counts x(t,d), Eq. (1)
3:      N <- N + 1; update df(t), N_s and df_s(t); set idf_ref(t) for terms seen first
4:      score the terms of d, Eqs. (2)-(5); K_d, w(.,d), s_K(d), s_K+1(d) <- Eq. (6)
5:      C(d) <- last P postings of each t in K_d; r(d,j) for j in C(d), Eq. (8)
6:      append (d, w(t,d)) to the postings of each t in K_d; n(t,u) += 1 for t, u in K_d
7:      link d to the top L items of C(d) with r >= theta_r; each keeps <= L_max links
8:      if Eq. (12) holds for j* = argmax_j r_0(d,j): d refers to the original of j*
9:      place d in the partition p(d) of its dominant community, Eq. (14)
10: at the end of day tau:
11:     append the terms of the day's items to the full-text postings
12:     D <- {t : |idf(t) - idf_ref(t)| > eps}, Eq. (10); idf_ref(t) <- idf(t) for t in D
13:     R <- items selected by Eq. (11) for t in D and for t whose b_s(t) moved by > eps_b
14:     for each d in R: recompute K_d; if it changed, update its postings and n(t,u)
15:         and re-weight its links by Eq. (8), dropping those below theta_r
16:     weekly, and on each of the first seven days: label propagation, Eq. (13)
```

### 5.3 Drift-triggered lazy refresh

As the collection grows, $\mathrm{idf}(t)$ changes, and with it the scores of Eq. (5) and possibly the keyword sets of old items. In a collection whose composition does not change, the IDF of a term is stable, since its document frequency grows with $N$. It drifts when the share of items that contain the term changes: when a topic rises or fades, when a new name appears, or while the collection is still small. The refresh therefore works per term. Each term keeps the reference value $\mathrm{idf}_{\mathrm{ref}}(t)$ that was in force when it last triggered a refresh. At the end of each day the terms
$$D=\{\,t:\ |\mathrm{idf}(t)-\mathrm{idf}_{\mathrm{ref}}(t)|>\varepsilon\,\}\qquad(10)$$
are collected, with $\varepsilon=0.05$, and their reference values are reset. A change of the IDF of $t$ can alter the keyword set of item $d$ only in two ways: a keyword point can fall below the strongest term outside the set, or another term can rise above the weakest keyword point. With $s'(t,d)$ the score of $t$ under the new IDF, the item is re-examined only if
$$\big(t\in K_d\ \wedge\ s'(t,d)<s_{K+1}(d)\big)\ \ \vee\ \ \big(t\notin K_d\ \wedge\ s'(t,d)>s_K(d)\big),\qquad(11)$$
which is evaluated over the full-text postings of $t$ without touching the items themselves. Fig. 2(b) illustrates the test. A re-examined item is scored again with the current statistics. If its keyword set changes, its postings and co-occurrence counts are updated, and its stored links are re-weighted by Eq. (8), links that fall below $\theta_r$ being dropped; otherwise only the weights in its postings are updated. A re-examined item does not search for new candidates: the recent postings that serve a new item would offer an old item only recent items. In a first version of the engine that did so, links to the item's own event were replaced by links to unrelated news, and the event recall of the links on the streams of Section 7 was 0.845 instead of 0.903. Later items reach the old item through its new keyword points instead. The source factor is refreshed in the same way when $b_s(t)$ changes by more than $\varepsilon_b=0.1$.

The refresh is not exact, but its error is bounded. Whenever the reference IDF of a term is reset, Eq. (11) is evaluated with the new value for every item that contains the term, and until the next reset the IDF stays within $\varepsilon$ of that value, so after the test the IDF moves the score of the term by at most $\varepsilon\,\mathrm{tf}(t,d)\,b_{s_d}(t)$, and the source factor, refreshed in the same way, by at most $\varepsilon_b\,\mathrm{tf}(t,d)\,\mathrm{idf}(t)$. A keyword set can therefore be wrong about a term only if the score of that term lies within the sum of these margins of the boundary scores $s_K(d)$ or $s_{K+1}(d)$, which are themselves stored from the last re-examination; the joint effect of several small drifts is not covered by this argument. Listing 3 gives the two tests.

**Listing 3.** Drift detection and the boundary test of the lazy refresh.

```python
def drifted_terms(idf_now, idf_ref, eps=0.05):
    """Eq. (10): terms whose IDF moved by more than eps since their last trigger."""
    out = [t for t, v in idf_now.items() if abs(v - idf_ref.setdefault(t, v)) > eps]
    for t in out:
        idf_ref[t] = idf_now[t]
    return out


def items_to_recheck(t, idf_t, items_with, keyword_sets, s_k, s_k1, tf, factor):
    """Eq. (11): items whose keyword set can change when t takes the IDF idf_t."""
    out = []
    for d in items_with[t]:
        s_new = tf[d][t] * idf_t * factor(d, t)
        if t in keyword_sets[d]:
            if s_new < s_k1[d]:                 # a keyword point may leave the set
                out.append(d)
        elif s_new > s_k[d]:                    # another term may enter it
            out.append(d)
    return out
```

![](figures/fig2_generation.png)

Fig. 2. Generation of the dynamic data link graph: (a) the steps on the arrival of an item and at the end of each day, and (b) the boundary test of Eq. (11), which re-examines an item only when a drifted term can cross the boundary of its keyword set.

### 5.4 Duplicate merging

A repost shares its keyword points with the original, so the candidates of Eq. (9) contain the original, and no separate fingerprint index is needed. Let $j^{*}$ be the candidate with the largest direct relation $r_0(d,j)$, the relation of Eq. (8) with $\mu=0$, accumulated over the scanned postings. Item $d$ is a near-duplicate of $j^{*}$ if
$$r_0(d,j^{*})\ge\theta_{\mathrm{dup}}\quad\wedge\quad J(B_d,B_{j^{*}})=\frac{|B_d\cap B_{j^{*}}|}{|B_d\cup B_{j^{*}}|}\ge\theta_J,\qquad(12)$$
where $B_d$ is the set of body words of $d$ without its template terms ($b_{s_d}(t)<0.5$), $\theta_{\mathrm{dup}}=0.8$ and $\theta_J=0.7$. The first condition uses keyword points, which the source factor has already freed of template text, and the second confirms the match on the full body. A duplicate keeps its own source, time, URL and links, but its body is stored as a reference to the original of $j^{*}$ together with the words it adds, and search results show the original once with the list of the sources that carried it.

### 5.5 Keyword communities and storage placement

The association graph groups keyword points into communities. Once a week, and on each of the first seven days, the labels are updated by label propagation [22]: visiting the keyword points in random order, each takes the label with the largest total association among its neighbours in the association graph, which links all pairs with $n(t,u)\ge c_{\min}$ and $a(t,u)\ge\theta_a$, without the limit of $n_A$ per keyword point,
$$\ell(t)\leftarrow\underset{g}{\arg\max}\sum_{u:\ \ell(u)=g}a(t,u),\qquad(13)$$
until no label changes or ten passes are made. Each run starts from the labels of the previous run and gives new keyword points their own label, so that the communities persist and grow, in the spirit of the dynamic label propagation of DyLPA [23]. Communities with fewer than five keyword points are not used. A new item is placed in the partition of its dominant community,
$$p(d)=\underset{g}{\arg\max}\sum_{t\in K_d:\ \ell(t)=g}w(t,d),\qquad(14)$$
and items whose keyword points carry no label go to a general partition. A partition is an append-only sequence of blocks of 32 items, implemented as a PostgreSQL table partition clustered by insertion order. Items are not moved when labels change. Labels change mostly while the communities form, so that at the end of a stream the items occupied on average 23.7 partitions against 16.1 communities; placement costs nothing beyond the computation of Eq. (14).

### 5.6 Search over the graph

A query is segmented like an item, and each query term is weighted by its IDF, normalized to unit length as $\hat{q}$. The query vector is expanded over the associations and matched against the keyword postings, and the best items pass part of their score to the items they link to:
$$S(d)=\sum_{t}v_q(t)\,w(t,d),\quad \mathbf{v}_q=\hat{\mathbf{q}}+\mu_Q\mathbf{A}^{\top}\hat{\mathbf{q}},\qquad S'(d)=S(d)+\lambda\max_{j\in T:\ d\in\mathcal{L}(j)}r(j,d)\,S(j),\qquad(15)$$
where $T$ holds the 100 best items by $S$, $\mathcal{L}(j)$ the stored links of $j$ with their weights $r(j,d)$, $\mu_Q=0.5$ and $\lambda=0.3$. The maximum, rather than a sum, keeps an item that is linked to many good results from overtaking the results themselves. Graph search covers the topical side of a query, while exact words in rare details are better served by the full-text index. The system therefore fuses the two rankings by reciprocal rank fusion,
$$\mathrm{RRF}(d)=\sum_{m\in\{\mathrm{BM25},\,\mathrm{graph}\}}\frac{1}{k_{\mathrm{RRF}}+\mathrm{rank}_m(d)},\qquad(16)$$
with the customary $k_{\mathrm{RRF}}=60$, which needs no calibration of the two scores.

### 5.7 Management functions and complexity

The topic view lists the communities with their strongest keyword points and their items, replacing the category tree that the analysts maintained by hand. A community is flagged as hot when the items placed in it during the last seven days number at least 30 and at least three times its average weekly count over the previous four weeks. Deleting an item removes its postings, decrements its co-occurrence counts and drops its links, and an item past its retention period is moved to cold storage only when none of its links leads to an item still in use. The hot rule is evaluated in Section 7.7; deletion and retention are system functions that the replays do not exercise.

For an item with $n_d$ distinct terms, extraction costs $O(n_d\log n_d)$, linking $O(KP+L\log L_{\max})$ and the co-occurrence update $O(K^2)$, so an insertion scans a bounded number of postings; our implementation also accumulates relations in an array over all item identifiers, which makes the time per insertion grow slowly with $N$ (Section 7.4). The association rows of a keyword point cost $O(|V_K|)$ at most once a day, the refresh costs $O(\sum_{t\in D}\mathrm{df}(t))$ for the boundary test plus one extraction per selected item, and label propagation, run over a dense matrix of a few thousand keyword points, took 0.53 s per run in the timing replay of Section 7.4. A full rebuild repeats extraction and linking for all $N$ items.

## 6. Implementation of the data collection system

### 6.1 Architecture

Fig. 3 shows the system built with the proposed method. It has five layers and a web console, and each layer runs as ordinary processes on CPU servers.

![](figures/fig3_architecture.png)

Fig. 3. Architecture of the data collection system with the dynamic data link graph.

The collection layer holds a Python crawler adapter with an extraction template for each website, connectors for the RSS feeds and JSON interfaces of the journal and patent services, and an importer for PDF and Word files; a scheduler starts them at intervals set per source and appends every collected item to a Redis stream. The processing layer removes markup and advertisements, applies the template of the source, parses the fields and segments the text as in Section 4.1. The graph layer is a single Python process, the graph engine, which consumes the items in arrival order, implements Eqs. (1)–(14) and keeps the statistics, postings, co-occurrence counts and links in memory, writing every change to the database in batches. The storage layer is a PostgreSQL database partitioned as in Section 5.5, with MinIO object storage for raw pages and attachments, and the service layer offers a REST interface written with FastAPI. The console, built with Vue 3 and ECharts, shows an item with its keyword points and links as a small graph that the analyst can expand.

### 6.2 Data model, consistency and deployment

The graph is persisted in six tables: items (with source, time, URL, partition, duplicate reference, body or reference and the boundary scores of Eq. (11)), keyword points (with $\mathrm{df}(t)$, $n(t)$, reference IDF and community label), item–keyword edges, co-occurrence counts, links, and the postings of the full-text index. The item table is list-partitioned by community and each partition is clustered in insertion order, so that the items of a community lie in consecutive pages. At the end of the replays of Section 7 the graph held on average 95,732 items, 2,416 keyword points, 16.5 link entries per item, 15,698 keyword associations and 16.1 communities. The graph engine is the only writer. It processes the items of a day as they arrive, runs the refresh at 01:00 and label propagation on Sunday nights, and writes each batch of changes in one transaction together with the position in the Redis stream that it reflects; after a restart it loads the nightly snapshot of its state and replays the stream from that position, which reproduces the same state because every step is deterministic given the arrival order and a fixed seed. The system runs on three servers, for collection (8 cores, 32 GB), for the engine and services (16 cores, 64 GB) and for the database (16 cores, 128 GB, 4 TB of solid-state storage), and two engineers maintain it. No graphics processor or model service is involved; the segmentation dictionary and the parameters of Section 4 are plain files under version control.

## 7. Experiments and results

### 7.1 Replays and setup

Relations between items cannot be labelled by hand for a collection of this size, and the collected items cannot be published. We therefore built a stream generator calibrated on the collection logs of 2025 and 2026, which produces streams with the same sources, volumes and text statistics, together with labels that are known by construction. Each stream covers 1 January 2025 to 30 June 2026, with fewer items at weekends and a growth of about 25% in daily volume. Each item belongs to one of the 16 topics and one of their 64 subtopics, about a fifth also touch a second topic, and the topic shares follow the trends of the logs: the low-altitude economy appears in spring 2025, data elements grow, coal and thermal power decline, and artificial intelligence peaks early in 2025. About 900 events, such as the opening of a production line, each bring a burst of items that name the same place and company, and news websites and WeChat accounts repost items of other sources with their own templates, small edits and occasional truncation. The words come from topic, subtopic and general vocabularies and from names of places and companies, 29 concepts have two or three surface forms, and templates leak into the bodies at the rate observed for each source (Table 1). We generated 15 streams with different random seeds and report means over them. Traces and examples come from the stream with the median number of items, 95,691.

Table 1. Composition of the replayed streams (means over 15 streams; words per item after preprocessing).

| Source type | Sources | Items | Share (%) | Words per item | With tags (%) | Template leaked (%) | Reposts (%) | Event items (%) |
|--------------------------|--------|--------|------|-------|------|--------|-------|------|
| Government portals | 8 | 18,224 | 19.0 | 277.1 | 40.0 | 91.9 | 0.0 | 18.6 |
| News websites | 10 | 35,555 | 37.1 | 214.4 | 0.0 | 70.6 | 29.9 | 24.1 |
| Enterprise announcements | 6 | 8,268 | 8.6 | 153.3 | 0.0 | 75.0 | 0.0 | 18.7 |
| Journal abstracts | 4 | 8,101 | 8.5 | 137.5 | 100.0 | 29.4 | 0.0 | 0.0 |
| Patent abstracts | 4 | 6,743 | 7.0 | 159.6 | 0.0 | 94.8 | 0.0 | 0.0 |
| WeChat official accounts | 4 | 18,841 | 19.7 | 238.5 | 0.0 | 90.8 | 29.8 | 24.0 |
| All | 36 | 95,732 | 100.0 | 215.4 | 16.1 | 77.2 | 17.0 | 18.8 |

The labels give three kinds of ground truth. The reference keywords of an item are the names of its event, the terms of its subtopic that it contains and the terms of its topic that it uses at least three times or in its title or tags, at most ten and 9.2 on average. Two items are related with grade 2 if they report the same event and with grade 1 if they share a subtopic. A repost is a near-duplicate of its original and of the other reposts of the same original. All TF-IDF variants see the same segmented words of all fields, while TextRank reads the title and body as a word sequence, since tags are not running text; the dynamic graph is evaluated in the state it reached at the end of the stream. Keyword quality was measured on 1,500 items sampled from the originals of each stream that have at least three reference keywords, related items on 1,000 sampled originals, and search on 100 event queries and 100 topic queries per stream, described in Section 7.5. The parameters of Sections 4 and 5 were set on a separate development stream at a fifth of the volume, which is not part of the reported results. The quality measurements ran ten replays in parallel. All timings were measured in a separate replay of the reported stream with no other load, in one Python 3.15 process on a workstation with an AMD Ryzen 5 3600 processor and 64 GB of memory.

### 7.2 Keyword extraction

Table 2 shows the keywords of three items, and Table 3 compares the extractors. Plain TF-IDF uses raw counts over all fields, the inverse document frequency of Eq. (3) and no source factor. TF ranks by the field-weighted count alone. TextRank ranks single words in an unweighted co-occurrence graph with a window of two words, the best setting of its authors [16], and the usual damping factor of 0.85, without the part-of-speech filter and the merging of adjacent keywords of the original. All TF-IDF variants use the statistics of the complete stream.

Table 2. The six best keywords of the first sampled item of three source types whose template leaked into the body (reported stream). Words that are not reference keywords are marked with an asterisk.

| Item | Plain TF-IDF | Proposed method |
|------------------|------------------------------------|------------------------------------|
| Government portal (ecology and environment) | environmental protection, landfill, carbon emission, waste sorting, ecological environment, hazardous waste | waste incineration, landfill, environmental protection, waste sorting, hazardous waste, carbon emission |
| News website (data elements) | data exchange center, data element, development\*, data asset, data product, data governance | data exchange center, data asset, data element, listing transaction, data product, data exchange |
| Patent abstract (intelligent manufacturing) | robot arm, reducer, servo motor, intelligent manufacturing, industrial robot, welding robot | reducer, robot arm, servo motor, welding robot, collaborative robot, intelligent manufacturing |

Table 3. Keyword extraction against the reference keywords (means over 15 streams; P, R and F1 at 5 and 10 keywords, F1 computed from the P and R shown; template words as a share of the top ten).

| Method | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | Template words (%) |
|----------------------------------|-------|-------|-------|-------|-------|-------|---------|
| TF, field-weighted counts | 0.495 | 0.276 | 0.354 | 0.530 | 0.587 | 0.557 | 0.0 |
| TextRank | 0.395 | 0.218 | 0.281 | 0.436 | 0.477 | 0.456 | 0.8 |
| Plain TF-IDF | 0.831 | 0.460 | 0.592 | 0.721 | 0.788 | 0.753 | 3.6 |
| **Proposed method** | **0.965** | **0.538** | **0.691** | **0.819** | **0.898** | **0.857** | **0.8** |
| Proposed without field weights | 0.950 | 0.527 | 0.678 | 0.793 | 0.869 | 0.829 | 1.3 |
| Proposed without sublinear TF | 0.871 | 0.486 | 0.624 | 0.759 | 0.833 | 0.794 | 0.3 |
| Proposed without source factor | 0.957 | 0.533 | 0.685 | 0.809 | 0.886 | 0.846 | 4.3 |
| Proposed, kept by the lazy refresh | 0.965 | 0.538 | 0.691 | 0.819 | 0.898 | 0.857 | 0.8 |
| Proposed, kept from insertion | 0.964 | 0.537 | 0.690 | 0.818 | 0.897 | 0.856 | 0.9 |

The proposed extractor reached a precision of 0.819 and a recall of 0.898 at ten keywords, against 0.721 and 0.788 for plain TF-IDF, an F1 gain of 10.4 points (the standard deviation of the precision across streams was 0.005). TF and TextRank, which ignore document frequencies, reached precisions of 0.530 and 0.436, since frequent general words such as 发展 (development) and 企业 (enterprise) dominate both the counts and the co-occurrence graph of an item. Among the components, the sublinear term frequency contributed most, 6.3 points of F1, because raw counts let general words that recur in a long body displace topical terms; the second item of Table 2 shows the effect. The field weights contributed 2.8 points, most for journal abstracts, whose author keywords they weight (precision fell by 0.064 without them, against 0.017 to 0.030 for the other types), and the source factor 1.1 points, while it cut the share of template words among the keywords from 4.3% to 0.8% (Fig. 4(b)). The template words that remained were type-level words, which the source factor cannot see: on the reported stream they made up 2.3%, 2.1% and 1.1% of the keywords of enterprise announcements, patent abstracts and journal abstracts, whose type-level words have median IDF values of 3.9, 4.3 and 4.7 against 4.1 for core topical terms, and at most 0.21% for the other types, while source-specific template words had vanished. None of the items of Table 2 shows a template word among its first six keywords.

Fig. 4(a) shows that the gain held for every source type. It was largest for journal abstracts, 12.5 points of precision, whose author keywords the field weights exploit, and the lowest precision remained that of enterprise announcements and patent abstracts, which have the fewest reference keywords per item (8.5 for enterprise announcements and 8.5 for patent abstracts on the reported stream, against 9.6 for government portals), so that fewer of ten keyword points can match.

![](figures/fig4_keywords.png)

Fig. 4. Keyword extraction: (a) precision at ten keywords by source type, and (b) template words among the top ten keywords of each extractor (means over 15 streams).

Over the whole stream, the keyword sets maintained by the lazy refresh had the same quality at the end as sets recomputed with the final statistics (precision 0.819 against 0.819), and the sets kept from insertion were barely worse (0.818). The difference shows for the items of the first month, whose keywords were extracted while the statistics came from a few thousand items: for these 3,861 items per stream, the precision of the sets kept from insertion was 0.810, against 0.818 with the refresh and 0.818 for a recomputation. The refresh matters mainly for the consistency of the graph, as Section 7.4 shows.

### 7.3 Related-item discovery

Table 4 compares ways of finding the ten items most related to a given item. The first four rows rank all items of the stream by a similarity over full term vectors, latent semantic analysis (LSA) with 128 dimensions or keyword sets; the next two rank all items by Eq. (8) with and without the association term; the last row reads the links that the dynamic graph stored during the stream. Precision at ten counts items of grade 1 or 2, and the event recall is the share of the other items of the same event, up to ten, found among the ten; it is averaged over the query items that belong to an event. Reposts of the query item and its original are excluded from all rankings.

Table 4. Related-item discovery for 1,000 items per stream (means ± standard deviations over 15 streams; time per query item on the reported stream).

| Method | P@10 | nDCG@10 | Event recall@10 | Stored per item | Time (ms) |
|-----------------------------|---------------|---------------|---------------|--------|------|
| Cosine, plain TF-IDF | 0.996 ± 0.001 | 0.955 ± 0.005 | 0.548 ± 0.034 | 86.6 terms | 7.20 |
| Cosine, proposed weights | 0.998 ± 0.001 | 0.990 ± 0.002 | 0.903 ± 0.017 | 86.6 terms | 8.50 |
| LSA, 128 dimensions | 0.996 ± 0.002 | 0.898 ± 0.007 | 0.032 ± 0.014 | 128 values | 0.94 |
| Jaccard of keyword sets | 0.995 ± 0.002 | 0.937 ± 0.005 | 0.377 ± 0.036 | 10 points | 2.38 |
| Eq. (8), $\mu=0$, all items | 0.997 ± 0.001 | 0.986 ± 0.002 | 0.863 ± 0.023 | 10 points | 0.60 |
| Eq. (8), $\mu=0.5$, all items | 0.992 ± 0.003 | 0.910 ± 0.007 | 0.175 ± 0.029 | 10 points | 0.89 |
| Dynamic graph links | 0.995 ± 0.002 | 0.988 ± 0.002 | 0.903 ± 0.017 | 16.5 links | 0.01 |

All methods placed related items in their top ten, with precisions between 0.992 and 0.998, because each subtopic holds about 1,500 items. The differences lie in whether the items of the same event come first. Among the rankings over all items, cosine similarity over all terms with the proposed weights was the strongest, with an nDCG@10 of 0.990 and an event recall of 0.903, and the relation of Eq. (8) over ten keyword points followed with 0.986 and 0.863, so that keeping ten keyword points instead of about 86.6 terms cost 4.0 points of event recall. Cosine similarity with plain TF-IDF weights reached 0.955 and 0.548, a Jaccard comparison of keyword sets 0.937 and 0.377, and LSA, which blurs the names that identify an event, 0.898 and 0.032. The links of the dynamic graph reached 0.988 and 0.903, more than the exact ranking by the same relation and the same event recall as the strongest ranking over all items. The difference comes from time. A new item is linked through the recent postings of its keyword points, where the other items of its event are, whereas a ranking over the whole collection also admits items of the same subtopic from other months whose keyword points are just as similar. The window of recent postings, introduced to bound the cost of an insertion, thus also acts as a prior for the matter an item belongs to. The association term hurt: with $\mu=0.5$ the event recall fell to 0.175, because the expansion adds topic-level keyword points that make items of the same subtopic look as related as items of the same event. This is why the links use $\mu_L=0$, while queries, which are short, use the expansion (Section 7.5). Fig. 5(a) summarizes the comparison.

![](figures/fig5_retrieval.png)

Fig. 5. Retrieval quality: (a) related-item discovery and (b) search, means over 15 streams.

### 7.4 Dynamic maintenance and update cost

Table 5 compares three ways of keeping the keyword sets: keeping the sets computed at insertion, the lazy refresh, and recomputing every set every night. Fig. 6 shows the work and cost on the reported stream and the agreement over all streams.

Table 5. Maintenance of the keyword sets (agreement at the end of the stream, means over 15 streams; work per day over the last 90 days, for the nightly policies the size of the collection at the end of the reported stream; times on the reported stream; the rebuild covers keyword sets, postings, co-occurrence counts and links, without duplicates, placement and communities).

| Policy | Sets equal to recomputation (%) | Mean Jaccard | Items re-examined per day | Time per day (s) |
|----------------------------------|--------------|--------|-------------|--------|
| Keep keyword sets from insertion | 88.4 | 0.9776 | 0 | 0 |
| **Lazy refresh (proposed)** | **97.4** | **0.9953** | **90** | **0.15** |
| Recompute all keyword sets nightly | 100.0 | 1.0000 | 95,691 | 4.5 |
| Rebuild the graph nightly | 100.0 | 1.0000 | 95,691 | 65.4 |

Without refresh, 88.4% of the keyword sets matched a recomputation with the final statistics. The lazy refresh raised this to 97.4%, and the mean Jaccard similarity from 0.9776 to 0.9953, while re-examining 90 items per day over the last 90 days, about 46.6% of the 193 items inserted per day and 0.09% of the collection, of which 29 changed their keyword set. Over the 18 months the refresh re-examined 63,603 items, 0.25% of the 25.1 million that nightly recomputation would have scored. Fig. 6(a) shows that the work of the refresh was largest in the first weeks, when the statistics of a small collection drift fastest; afterwards it was mostly below the number of new items, exceeding it on 16% of the days, while the collection grew to 95,691 items. Fig. 6(b) shows that keyword sets kept from insertion diverged most early in the stream, when the statistics changed fastest (76.4% equal at the first checkpoint, after two months), whereas the lazy refresh kept at least 96.3% equal throughout.

![](figures/fig6_maintenance.png)

Fig. 6. Maintenance: (a) items in the collection, items inserted and items re-examined per day on the reported stream, (b) share of keyword sets equal to a recomputation with the current statistics, averaged over 15 streams, and (c) time of a day's updates against the time of a full rebuild of the graph on the reported stream.

The update cost decides whether the graph can be kept current. An item was inserted in 0.46 ms at the median and 2.46 ms at the 99th percentile, including extraction, linking, the duplicate check and placement, and the end-of-day refresh took 0.15 s on average over the last 90 days, including label propagation on the days it ran. A day of updates took 0.29 s in total, while a full rebuild of the keyword sets and links took 65.4 s at the end of the stream, against 8.6 s when the collection was a quarter of that size (Fig. 6(c)); recomputing the keyword sets alone took 4.5 s. The daily cost grew much more slowly than the collection: a day of updates took 0.20 s on average in the first 90 days and 0.29 s in the last 90, while the collection grew 6.8-fold after the first 90 days. The mean insertion time rose from 0.45 to 0.70 ms, because our implementation accumulates relations in an array over all item identifiers, which a hash map would avoid.

### 7.5 Search

Two kinds of queries were generated for each stream. An event query combines the name of the place or company of an event with at least eight items with a term of its subtopic, as an analyst looking for news of a project would; the items of the event have grade 2 and the other items of the subtopic grade 1. A topic query is a single subtopic term, in one of its surface forms chosen at random, and all items of the subtopic are relevant; the R-precision, the precision at rank $R$ for $R$ relevant items, measures how completely a ranking gathers them. Of the relevant items of a topic query, 4.9% do not contain the query term at all. Table 6 compares BM25 over the full-text index ($k_1=1.2$ and a length normalization of 0.75), cosine similarity with plain TF-IDF, graph search over the keyword postings without and with association expansion and link propagation, and the fusion of BM25 and graph search by Eq. (16).

Table 6. Search results (means over 15 streams with 100 event and 100 topic queries each; mean time per query on the reported stream).

| Method | Event P@10 | Event nDCG@10 | Event R@100 | Topic R-precision | Time (ms) |
|----------------------------------|-------|-------|-------|-------|-------|
| BM25, full-text index | 0.967 | 0.888 | 0.939 | 0.898 | 0.98 |
| Cosine, plain TF-IDF | 0.799 | 0.715 | 0.775 | 0.897 | 0.82 |
| Graph: keyword postings | 0.885 | 0.820 | 0.890 | 0.848 | 0.73 |
| Graph: with association, $\mu_Q=0.5$ | 0.975 | 0.882 | 0.881 | 0.981 | 1.44 |
| Graph: with association and links | 0.975 | 0.883 | 0.893 | 0.982 | 3.61 |
| Fusion of BM25 and graph, Eq. (16) | 0.978 | 0.891 | 0.945 | 0.945 | 5.99 |

For event queries BM25 was already strong, with an nDCG@10 of 0.888 and a recall of the event of 0.939 in the top 100, since the name of a place or company is a rare and exact word. Graph search over keyword postings alone reached 0.820, because an item in which the event name is not among the ten keyword points cannot be found through it, and association expansion raised it to 0.882, with a higher precision at ten than BM25 (0.975 against 0.967). The fusion matched BM25 in nDCG@10 (0.891) with the highest precision at ten (0.978) and the highest recall (0.945). For topic queries the order reversed. BM25 reached an R-precision of 0.898, limited by the items that use another surface form or do not repeat the query term, while graph search with association expansion reached 0.981, because the expansion adds the keyword points that co-occur with the query term, such as the other form of an abbreviation and the other terms of the subtopic. The fusion lay between the two, at 0.945. Link propagation changed little, raising the event recall from 0.881 to 0.893. The console therefore uses the fused ranking for free-text search and graph search for the topic view. Fig. 5(b) summarizes the results.

### 7.6 Storage: duplicates and placement

Table 7 compares the duplicate check of Eq. (12) with an exact hash of the body and with 64-bit SimHash fingerprints over TF-IDF-weighted body words, compared with all earlier items at a Hamming distance of at most three, the setting of Manku et al. [24].

Table 7. Detection of reposts (means over 15 streams, with 16,241 reposts per stream on average; body text saved by storing duplicates as references).

| Method | Flagged items | Precision | Recall | F1 | Body text saved (%) |
|----------------------------------|--------|-------|-------|-------|-----------|
| Exact hash of the body | 7 | 1.000 | 0.000 | 0.000 | 0.0 |
| SimHash, 64 bits, $k=3$ | 19,120 | 0.412 | 0.484 | 0.445 | – |
| **Proposed check, Eq. (12)** | **15,707** | **1.000** | **0.967** | **0.983** | **16.7** |

The exact hash found almost nothing, because reposts carry other templates and small edits. SimHash flagged 19,120 items but reached a precision of only 0.412 and a recall of 0.484: template words and truncation move the fingerprints of true reposts apart, while items about the same matter, written from the same vocabulary, can fall within three bits of each other, so that about 11,240 items per stream would have been merged wrongly. The proposed check found 96.7% of the reposts with a precision of 1.000, because the keyword points of a repost, freed of template words by the source factor, match those of its original almost exactly, and the second condition on the template-free bodies rejects items that only share a subject. Storing the duplicates as references saved 16.7% of the body text, and it required no index beyond the keyword postings (Fig. 7(b)).

Fig. 7(a) compares three placements of the items in blocks of 32 for three kinds of request: an item with its ten links, the items of a subtopic over 30 days (83.1 items on average), as the topic view shows them, and all items of one day (174.6 on average), as the daily export reads them. Placement by keyword community reduced the blocks read for an item and its links from 10.2 in arrival order to 6.3, by 38%, and for a subtopic over 30 days from 57.3 to 10.9, by 81%, since the items of a subtopic share the partition of their community. Placement by source did not help these requests (10.3 and 56.1 blocks). The price was paid by the daily export, which read 20.8 blocks instead of 6.4, 3.2 times as many, because the items of a day are spread over the partitions of all communities. Since the export runs once a night and the related-item and topic requests run all day, the company accepted this trade.

### 7.7 Topic organization and hot keyword points

The keyword communities organized the collection by topic with little supervision. Label propagation found between 16 and 17 communities of at least five keyword points in each stream, and only 0.17% of the items lacked a labelled keyword point and went to the general partition. Over the items in labelled partitions, the normalized mutual information between the partition of an item and its topic was 0.990, and with its subtopic 0.804, so that the communities correspond to the topics, while the subtopics are mixed within them. On the reported stream, the community of the low-altitude economy, that is, the partition whose items were mostly on that topic, with the strongest keyword points low-altitude economy, low-altitude industry, drone, drone inspection, aerial survey, low-altitude intelligent network, was flagged as hot on 10 April 2025, when 33 items had been placed in it within seven days, 45 days before the topic reached half of its final daily volume (Fig. 7(c)). For the analysts this is the point at which a new topic deserves its own briefing.

![](figures/fig7_storage.png)

Fig. 7. Storage and management: (a) blocks read per request relative to storage in arrival order and (b) precision and recall of repost detection, means over 15 streams; (c) items placed in the community of the low-altitude economy within seven days on the reported stream, with the threshold of the hot rule of Section 5.7.

### 7.8 Ablation study

Table 8 removes one part of the method at a time on three of the streams, using the dynamic graph as it stood at the end of each stream.

Table 8. Ablation on three streams (keyword precision of the maintained keyword sets; links of the dynamic graph; event queries with the fused ranking; topic queries with graph search; repost recall of the duplicate check; three streams, so that the values of the full method differ slightly from the 15-stream means of Tables 3–7).

| Variant | Keyword P@10 | Links nDCG@10 | Links event recall | Event queries nDCG@10 | Topic queries R-prec. | Repost recall | Re-examined per day |
|---------------------------|---------|---------|---------|---------|---------|---------|---------|
| **Full method** | **0.821** | **0.989** | **0.909** | **0.877** | **0.981** | **0.969** | **104** |
| Without source factor | 0.810 | 0.988 | 0.906 | 0.875 | 0.980 | 0.940 | 105 |
| Without field weights | 0.795 | 0.983 | 0.864 | 0.878 | 0.981 | 0.959 | 106 |
| Without sublinear TF | 0.759 | 0.971 | 0.747 | 0.848 | 0.985 | 0.873 | 49 |
| Without lazy refresh | 0.821 | 0.989 | 0.912 | 0.875 | 0.981 | 0.968 | 0 |
| Links with $\mu_L=0.5$ | 0.821 | 0.931 | 0.432 | 0.869 | 0.981 | 0.969 | 104 |
| Without posting window | 0.821 | 0.985 | 0.847 | 0.876 | 0.981 | 0.949 | 104 |

The sublinear term frequency mattered most. Without it the precision of the maintained keyword sets fell from 0.821 to 0.759, the event recall of the links from 0.909 to 0.747, the nDCG@10 of event queries from 0.877 to 0.848 and the repost recall from 0.969 to 0.873, because general words that recur in long bodies became keyword points of many unrelated items; only topic search, which matches a single term in either case, did not suffer (0.985). Without the field weights the event recall of the links fell to 0.864, since titles name events. Without the source factor, template words rose from 0.8% to 4.3% of the keywords (Table 3) and the repost recall fell to 0.940, because the template words of the reposting source entered both the keyword vector of a repost and the body comparison of Eq. (12). Without the lazy refresh, links and search stayed within the spread of the streams (event recall 0.912), but only 88.4% of the keyword sets matched a recomputation (Table 5); the refresh serves the consistency of the graph and the keywords of the earliest items (Section 7.2) rather than the retrieval measures. Links built with the association term lost most of their event recall (0.432), as Section 7.3 anticipated. Without the posting window, every insertion scanned the complete postings of its keyword points and reached back to older items of the same subtopic, so that the event recall of the links fell to 0.847, the repost recall to 0.949, and the blocks read for an item and its links rose from 6.3 to 9.1; in the timing replay the mean insertion time grew 1.7-fold. The window, introduced to bound the cost of an insertion, therefore also improves the graph.

### 7.9 Sensitivity to the parameters

Fig. 8 varies four parameters on three streams, one at a time, with the others at their defaults, so that the values at the defaults differ slightly from the 15-stream means. More keyword points per item gave better links (Fig. 8(a)): their event recall rose from 0.858 with $K=5$ to 0.909 with the default $K=10$ and 0.931 with $K=15$, at the price of a keyword index that grows in proportion to $K$, so a deployment with spare storage could raise $K$. The drift threshold traded agreement for work (Fig. 8(b, c)): $\varepsilon=0.02$ kept 98.4% of the keyword sets equal to a recomputation with 164 re-examinations per day, the default $\varepsilon=0.05$ kept 97.4% with 104, and $\varepsilon=0.4$ kept 92.3% with 30, while the links and search did not change measurably. The posting window changed the quality of the links (Fig. 8(d)). The event recall of the links peaked at 0.923 with $P=100$ and declined slowly to 0.909 at the default $P=400$ and 0.900 at $P=800$, while the blocks read for an item and its links rose from 4.3 to 6.7, because a longer window admits older items of the same subtopic. A window of 100 to 200 postings would therefore have served the replays slightly better than the default, which was set on the development stream. The coverage scale of the source factor hardly mattered (Fig. 8(e, f)): between $\theta_b=0.1$ and $0.5$ the keyword precision stayed at 0.821 and template words at about 0.8%, and only $\theta_b=0.8$ let them rise, to 0.9%, since template terms have a concentration of one and coverages mostly above these values (median 0.76, and 90% at least 0.5).

![](figures/fig8_sensitivity.png)

Fig. 8. Sensitivity on three streams: (a) links against the number of keyword points, (b) agreement and (c) work of the refresh against the drift threshold, (d) links against the posting window, and (e) keyword precision and (f) template words against the coverage scale of the source factor. Grey lines mark the defaults.

## 8. Discussion

### 8.1 Why the method works

The results rest on three properties of the streams, which the generator reproduces from the collection logs. First, what distinguishes an item from the rest of the collection is concentrated in a few words: the names of an event, the terms of a subtopic and some characteristic terms of a topic. Ten keyword points per item kept enough of them for the links to find 90.3% of the other items of an event, up to ten per item, from keyword postings that number 11.6% of the postings of the full-text index. The template of a source is also a few words, frequent within the source and absent elsewhere, which coverage and concentration together identify. Second, the drift of the corpus statistics is concentrated as well. In the last three months of a stream only about 44 terms a day moved their IDF by more than $\varepsilon$ (642 in the first three months), and such a change can alter a keyword set only near its boundary, which the two scores stored with every item reveal without reading the item; this makes the refresh cheap. Third, links should connect items about the same matter, which the direct relation does best, while short queries benefit from the associations between keyword points; using the association term for links blurred events into subtopics (Sections 7.3 and 7.8).

The same structure serves the other functions at little extra cost: the candidates of the linking step already contain the original of a repost, and the communities of keyword points, which correspond to the topics, put the items requested together into the same blocks. Each function reuses the postings and counts that the graph keeps anyway, so the system needs no model service, no fingerprint index and no separate topic model.

### 8.2 Deployment and generalization

The method suits any collection system that gathers text from many sources and adds to it continuously, such as the work orders of a government hotline or the documents of an enterprise archive. The field weights must follow the fields that the sources provide, the source factor needs enough items per source to estimate coverage, and the segmentation dictionary must be maintained as new names appear, since a name split into common words cannot become a keyword point. Section 7.9 showed that the coverage scale is uncritical and that the drift threshold trades agreement for work smoothly without affecting retrieval, while the number of keyword points and the posting window deserve tuning on a sample of the new collection. The engine kept its state in memory with dense co-occurrence counts for the 2,525 distinct terms of the replays; a vocabulary of hundreds of thousands of terms would need sparse counts, which the algorithms allow, and tens of millions of items would call for partitioning the engine by community.

### 8.3 Limitations and threats to validity

The evaluation has several limitations. The streams were generated, not collected. They were calibrated on the logs of the collection system and reproduce its sources, volumes, templates, reposts, events and trends, but their language is simpler than real text: word order within a sentence carries no meaning, the vocabulary is small, an event has only two names, and synonyms are limited to 29 concepts. The reference keywords and relevance grades were derived from the labels of the generator rather than judged by analysts, so they reward exactly the words the generator considered salient. They also count title and tag words three times and admit every subtopic term an item contains, the same emphasis as Eq. (1) and a choice that favours IDF-based extractors, so part of the advantage of the field weights and of TF-IDF over TF and TextRank is built into the reference. The results therefore show how the components behave relative to each other under controlled conditions; the absolute values, especially the high precisions and the near-perfect repost detection, should not be expected on real data. Because the word order is not meaningful, TextRank was disadvantaged, and extractors built on pre-trained language models [9, 10, 11] could not be compared at all; on real text they would likely extract better keyword points than TF-IDF, at the cost of model inference for every item.

The relevance grades of related items were coarse, so that precision at ten saturated and only the event-level measures discriminated between methods. The advantage of the links over rankings of the whole collection rests on the items of an event arriving within days of each other, as they do in the streams; matters that recur over months would not profit from the window of recent postings. Storage costs were counted in blocks rather than measured as input and output on the database, and timings come from a Python implementation on one workstation. The refresh bounds the error that each drifting term can cause, but not the joint effect of many small drifts below $\varepsilon$, which the agreement of 97.4% suggests is small but not zero. Label propagation found communities at the level of topics, not subtopics, so the topic view still needs the analysts to split large topics. Finally, the hot rule was calibrated on one emerging topic and may flag seasonal topics as well.

## 9. Conclusion

This paper studied keyword extraction with TF-IDF in a multi-source data collection system and the generation of a dynamic data link graph from the extracted keywords: ten keyword points per item from a field-weighted, source-aware TF-IDF, a relation model over shared and associated keyword points, and a graph that is linked, deduplicated, placed and refreshed incrementally. On 15 calibrated replays of 18 months of collection, the extractor reached a precision of 0.819 at ten keywords against 0.721 for plain TF-IDF, the refresh kept 97.4% of the keyword sets equal to a full recomputation while re-examining 90 items per day, the links reached an nDCG@10 of 0.988 for related items, graph search with association expansion reached an R-precision of 0.981 for topic queries against 0.898 for BM25, and the duplicate check found 96.7% of the reposts, while a day of updates took 0.29 s against 65.4 s for a rebuild. In future work we plan to evaluate the method on collected items labelled by the analysts, to keep sparse co-occurrence counts for larger vocabularies and to adapt the number of keyword points and the posting window to the collection.

## Acknowledgements

The authors would like to thank the analysts and engineers of the Data Services Department of Hanyuan Industrial Information Service Co., Ltd. for the collection logs from which the stream generator was calibrated and for their comments on the console.

## Funding

This work was supported in part by the Qinling–Bashan Digital Economy Research Fund under Grant QB2025-031 and by the Science and Technology Program of Qinling University of Information Technology under Grant QLIT-KJ2025-207.

## References

[1] Guo, P., Xiao, K., Wang, X., Li, D., 2024. Multi-source heterogeneous data access management framework and key technologies for electric power Internet of Things. Global Energy Interconnection 7 (1), 94–105.

[2] Zhang, Y., Cheng, J., Yang, Y., Li, H., Zheng, X., Chen, X., et al., 2020. COVID-19 public opinion and emotion monitoring system based on time series thermal new word mining. Computers, Materials & Continua 64 (3), 1415–1434.

[3] Salton, G., Buckley, C., 1988. Term-weighting approaches in automatic text retrieval. Information Processing & Management 24 (5), 513–523.

[4] Sun, J., 2020. Jieba Chinese text segmentation, version 0.42.1 [software]. GitHub repository, https://github.com/fxsjy/jieba (accessed 6 December 2026).

[5] Che, W., Feng, Y., Qin, L., Liu, T., 2021. N-LTP: an open-source neural language technology platform for Chinese. In: Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp. 42–49.

[6] Wang, Y., 2024. Research on the TF–IDF algorithm combined with semantics for automatic extraction of keywords from network news texts. Journal of Intelligent Systems 33 (1), 20230300.

[7] Jiang, Z., Gao, B., He, Y., Han, Y., Doyle, P., Zhu, Q., 2021. Text classification using novel term weighting scheme-based improved TF-IDF for internet media reports. Mathematical Problems in Engineering 2021, 6619088.

[8] Zhu, Z., Liang, J., Li, D., Yu, H., Liu, G., 2019. Hot topic detection based on a refined TF-IDF algorithm. IEEE Access 7, 26996–27007.

[9] Sun, Y., Qiu, H., Zheng, Y., Wang, Z., Zhang, C., 2020. SIFRank: a new baseline for unsupervised keyphrase extraction based on pre-trained language model. IEEE Access 8, 10896–10906.

[10] Zhang, L., Chen, Q., Wang, W., Deng, C., Zhang, S., Li, B., et al., 2022. MDERank: a masked document embedding rank approach for unsupervised keyphrase extraction. In: Findings of the Association for Computational Linguistics: ACL 2022, pp. 396–409.

[11] Kong, A., Zhao, S., Chen, H., Li, Q., Qin, Y., Sun, R., et al., 2023. PromptRank: unsupervised keyphrase extraction using prompt. In: Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 9788–9801.

[12] Song, M., Feng, Y., Jing, L., 2023. A survey on recent advances in keyphrase extraction from pre-trained language models. In: Findings of the Association for Computational Linguistics: EACL 2023, pp. 2153–2164.

[13] Peng, B., Zhu, Y., Liu, Y., Bo, X., Shi, H., Hong, C., et al., 2025. Graph retrieval-augmented generation: a survey. ACM Transactions on Information Systems 44 (2), 1–52.

[14] Guo, Z., Xia, L., Yu, Y., Ao, T., Huang, C., 2025. LightRAG: simple and fast retrieval-augmented generation. In: Findings of the Association for Computational Linguistics: EMNLP 2025, pp. 10746–10761.

[15] Robertson, S., Zaragoza, H., 2009. The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval 3 (4), 333–389.

[16] Mihalcea, R., Tarau, P., 2004. TextRank: bringing order into texts. In: Proceedings of the 2004 Conference on Empirical Methods in Natural Language Processing, pp. 404–411.

[17] Yao, L., Mao, C., Luo, Y., 2019. Graph convolutional networks for text classification. Proceedings of the AAAI Conference on Artificial Intelligence 33 (01), 7370–7377.

[18] Zhang, Y., Yu, X., Cui, Z., Wu, S., Wen, Z., Wang, L., 2020. Every document owns its structure: inductive text classification via graph neural networks. In: Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pp. 334–339.

[19] Deng, T., Gao, T., Xia, C., Pan, R., 2025. Overlapping community detection in statistical keyword co-occurrence network by Mixed-SCORE. IEEE Access 13, 151289–151303.

[20] Zhu, X., Feng, G., Serafini, M., Ma, X., Yu, J., Xie, L., et al., 2020. LiveGraph: a transactional graph storage system with purely sequential adjacency list scans. Proceedings of the VLDB Endowment 13 (7), 1020–1034.

[21] Li, C., Chen, H., Zhang, S., Hu, Y., Chen, C., Zhang, Z., et al., 2022. ByteGraph: a high-performance distributed graph database in ByteDance. Proceedings of the VLDB Endowment 15 (12), 3306–3318.

[22] Raghavan, U.N., Albert, R., Kumara, S., 2007. Near linear time algorithm to detect community structures in large-scale networks. Physical Review E 76 (3), 036106.

[23] Zhu, Y., Liu, M., Wang, Z., 2025. DyLPA: a dynamic label propagation algorithm for detecting evolving communities. Knowledge and Information Systems 67 (11), 10197–10218.

[24] Manku, G.S., Jain, A., Das Sarma, A., 2007. Detecting near-duplicates for web crawling. In: Proceedings of the 16th International Conference on World Wide Web (WWW '07), pp. 141–150.

[25] Zhao, S., Guo, X., Qu, Z., Zhang, Z., Yu, T., 2022. Intelligent retrieval method for power grid operation data based on improved SimHash and multi-attribute decision making. Scientific Reports 12 (1), 20994.

[26] Zhang, X., Chen, C., 2026. A drift-adaptive learned index with knowledge-graph-enhanced hybrid retrieval improves metadata management for large-scale scientific computing data. Scientific Reports, article in press, https://doi.org/10.1038/s41598-026-80566-2.

"""Parameters of Sections 4 and 5 of the paper, with the paper's defaults."""

DEFAULT = dict(
    # Section 4.2, Eqs. (1)-(5): field-weighted, source-aware TF-IDF
    K=10,                 # keyword points per item, Eq. (6)
    a_title=3.0,          # field weights alpha_f of Eq. (1)
    a_tags=3.0,
    a_body=1.0,
    sublinear=True,       # tf = 1 + ln x, Eq. (2); False uses x itself
    boiler=True,          # source factor b_s(t) of Eq. (4); False sets it to 1
    theta_b=0.3,          # coverage scale theta_b of Eq. (4)
    min_src=50,           # b_s(t) = 1 while source s has fewer items
    min_df=1,             # terms with a smaller df score 0
    # Section 4.4, Eqs. (7)-(8): associations and the relation of two items
    c_min=3,              # minimum co-occurrence count n(t,u)
    theta_a=0.2,          # minimum association a(t,u)
    A=8,                  # n_A: associations kept per keyword point
    mu_L=0.0,             # mu of Eq. (8) for links
    mu_Q=0.5,             # mu of Eq. (15) for queries
    E=10,                 # n_E: entries of the expansion kept outside K_i
    # Section 5.2, Eq. (9): insertion and linking
    L=10,                 # links made by a new item
    L_max=20,             # links stored per item
    theta_r=0.2,          # minimum relation of a link
    P=400,                # recent postings scanned per keyword point
    P_hub=50,             # ... for a keyword point in more than `hub` of the keyword sets
    hub=0.05,
    hub_after=2000,       # the shorter window applies once N exceeds this
    # Section 5.3, Eqs. (10)-(11): drift-triggered lazy refresh
    refresh=True,
    eps=0.05,             # IDF drift epsilon
    eps_b=0.1,            # source-factor drift epsilon_b
    # Section 5.4, Eq. (12): duplicate merging
    theta_dup=0.8,        # minimum direct relation r_0 to the best candidate
    jac_dup=0.7,          # theta_J: minimum Jaccard similarity of the template-free bodies
    tmpl_b=0.5,           # body words with b_s(t) below this are template terms
    # Section 5.5, Eqs. (13)-(14): keyword communities and placement
    lpa_first=7,          # label propagation on each of the first days ...
    lpa_every=7,          # ... and on every seventh day after that
    lpa_min=5,            # communities with fewer keyword points are not used
    lpa_passes=10,
    block=32,             # items per storage block
    # Section 5.6, Eqs. (15)-(16): search
    lam=0.3,              # lambda of the link propagation
    prop_top=100,         # |T|: best items that pass on part of their score
    k_rrf=60,             # k of reciprocal rank fusion
    bm25_k1=1.2,
    bm25_b=0.75,
)

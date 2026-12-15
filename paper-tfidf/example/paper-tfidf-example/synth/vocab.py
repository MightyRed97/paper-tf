"""Vocabulary of the simulated multi-source collection corpus (tokens are English glosses
of the segmented Chinese words; one token = one segmented word)."""

# Each topic: (name, 12 core terms, 4 subtopics x 5 terms). Canonical forms of synonym groups are used here.
TOPICS = [
    ("New energy vehicles",
     ["new energy vehicle", "power battery", "charging pile", "vehicle manufacturer", "electric drive",
      "battery swapping", "lithium battery", "automobile export", "vehicle sales", "charging station",
      "intelligent connected vehicle", "driving range"],
     [["solid-state battery", "electrolyte", "energy density", "cathode material", "pilot line"],
      ["supercharging", "charging network", "vehicle-to-grid", "residential charging", "charging operator"],
      ["autonomous driving", "lidar", "driver assistance", "road testing", "robotaxi"],
      ["battery recycling", "echelon utilization", "retired battery", "lithium recovery", "recycling network"]]),
    ("Photovoltaics and storage",
     ["photovoltaic", "solar cell", "PV module", "inverter", "distributed PV", "installed capacity",
      "silicon wafer", "polysilicon", "PV power station", "grid connection", "conversion efficiency",
      "rooftop solar"],
     [["perovskite", "tandem cell", "certified efficiency", "thin film", "stability test"],
      ["heterojunction", "TOPCon", "silver paste", "cell line", "mass production"],
      ["agrivoltaics", "fishery-solar complementary", "desert PV base", "land use", "ecological restoration"],
      ["energy storage", "storage power station", "peak shaving", "sodium-ion battery", "storage capacity"]]),
    ("Integrated circuits",
     ["integrated circuit", "chip", "wafer", "semiconductor", "packaging and testing", "foundry",
      "chip design", "process node", "EDA", "lithography", "semiconductor equipment", "power device"],
     [["advanced packaging", "chiplet", "3D integration", "packaging substrate", "interconnect"],
      ["silicon carbide", "gallium nitride", "epitaxy", "power module", "wide bandgap"],
      ["RISC-V", "processor core", "IP core", "tape-out", "design tool"],
      ["memory chip", "DRAM", "NAND flash", "storage controller", "capacity expansion"]]),
    ("Artificial intelligence",
     ["artificial intelligence", "large model", "computing power", "algorithm", "training data",
      "intelligent computing center", "model inference", "AI application", "machine learning",
      "deep learning", "GPU cluster", "open-source model"],
     [["large language model", "model parameters", "fine-tuning", "model evaluation", "intelligent agent"],
      ["computer vision", "image recognition", "object detection", "visual inspection", "video analysis"],
      ["computing power network", "data center", "liquid cooling", "AI server", "east-data-west-computing"],
      ["AI empowerment", "intelligent customer service", "AI for science", "model filing", "scenario application"]]),
    ("Biomedicine",
     ["biomedicine", "innovative drug", "clinical trial", "drug approval", "pharmaceutical company",
      "generic drug", "biological product", "medical insurance", "drug R&D", "active pharmaceutical ingredient",
      "vaccine", "traditional Chinese medicine"],
     [["antibody drug", "ADC", "monoclonal antibody", "licensing deal", "tumor indication"],
      ["cell therapy", "CAR-T", "gene therapy", "gene editing", "viral vector"],
      ["formula granule", "medicinal material", "TCM standard", "planting base", "decoction piece"],
      ["volume-based procurement", "bid price", "procurement catalogue", "price reduction", "supply guarantee"]]),
    ("Agricultural technology",
     ["agriculture", "grain production", "seed industry", "farmland", "agricultural machinery", "crop",
      "yield per mu", "planting", "agricultural product", "rural revitalization", "cooperative", "harvest"],
     [["breeding", "new variety", "germplasm resources", "hybrid rice", "variety approval"],
      ["smart agriculture", "agricultural drone", "precision irrigation", "soil sensor", "digital village"],
      ["high-standard farmland", "farmland water conservancy", "saline-alkali land", "land consolidation",
       "black soil protection"],
      ["livestock breeding", "pig farming", "dairy", "feed", "animal epidemic prevention"]]),
    ("Ecology and environment",
     ["environmental protection", "carbon emission", "pollution control", "ecological environment",
      "carbon neutrality", "emission reduction", "environmental monitoring", "green development", "wastewater",
      "air quality", "solid waste", "carbon peaking"],
     [["sewage treatment", "treatment plant", "discharge standard", "sludge", "pipe network"],
      ["carbon market", "carbon trading", "emission allowance", "CCER", "carbon accounting"],
      ["PM2.5", "ozone", "VOCs", "ultra-low emission", "heavy pollution weather"],
      ["waste sorting", "waste incineration", "hazardous waste", "resource utilization", "landfill"]]),
    ("Intelligent manufacturing",
     ["intelligent manufacturing", "industrial robot", "digital transformation", "smart factory",
      "production line", "industrial internet", "equipment manufacturing", "automation", "CNC machine tool",
      "manufacturing industry", "industrial software", "digital twin"],
     [["robot arm", "reducer", "servo motor", "collaborative robot", "welding robot"],
      ["industrial internet platform", "identification resolution", "5G factory", "edge computing",
       "equipment connection"],
      ["lighthouse factory", "benchmark factory", "lean production", "MES", "production efficiency"],
      ["five-axis machine tool", "spindle", "machining accuracy", "CNC system", "mold"]]),
    ("Low-altitude economy",
     ["low-altitude economy", "drone", "eVTOL", "general aviation", "airspace", "low-altitude flight",
      "flight route", "takeoff and landing site", "aircraft", "low-altitude tourism", "airworthiness certification",
      "flight service"],
     [["drone delivery", "logistics drone", "delivery route", "express package", "last mile"],
      ["flying car", "air taxi", "test flight", "vertiport", "manned flight"],
      ["low-altitude intelligent network", "flight control platform", "communication navigation surveillance",
       "airspace management", "low-altitude data"],
      ["drone inspection", "aerial survey", "emergency rescue", "drone spraying", "cultural tourism flight"]]),
    ("Hydrogen energy",
     ["hydrogen energy", "fuel cell", "hydrogen production", "hydrogen refueling station", "green hydrogen",
      "electrolyzer", "hydrogen storage", "hydrogen vehicle", "hydrogen industry chain",
      "proton exchange membrane", "hydrogen pipeline", "demonstration city cluster"],
     [["alkaline electrolysis", "PEM electrolysis", "electrolysis efficiency", "renewable hydrogen",
       "hydrogen cost"],
      ["fuel cell truck", "fuel cell stack", "membrane electrode", "bipolar plate", "demonstration operation"],
      ["liquid hydrogen", "high-pressure tank", "hydrogen transport", "green ammonia", "salt cavern"],
      ["hydrogen metallurgy", "green steel", "direct reduction", "coke replacement", "industrial hydrogen"]]),
    ("Data elements",
     ["data element", "digital economy", "data trading", "data asset", "public data", "data security",
      "data exchange", "data governance", "data resource", "data market", "data infrastructure",
      "data circulation"],
     [["data exchange center", "data product", "listing transaction", "data broker", "trading volume"],
      ["data asset entry", "asset valuation", "data property rights", "accounting treatment", "data financing"],
      ["authorized operation", "public data platform", "open data", "government data", "data sharing"],
      ["personal information protection", "cross-border data", "classification and grading",
       "privacy computing", "security assessment"]]),
    ("New materials",
     ["new materials", "advanced materials", "composite material", "rare earth", "graphene", "carbon fiber",
      "high-performance material", "material research", "special alloy", "functional material",
      "material industry", "magnetic material"],
     [["rare earth permanent magnet", "rare earth separation", "NdFeB", "rare earth quota",
       "magnetic performance"],
      ["graphene film", "carbon nanotube", "carbon fiber precursor", "thermal conductivity",
       "composite application"],
      ["titanium alloy", "aluminum alloy", "superalloy", "lightweight", "aerospace material"],
      ["engineering plastic", "polymer material", "biodegradable plastic", "polylactic acid", "film material"]]),
    ("Medical devices",
     ["medical device", "medical equipment", "device registration", "high-end medical equipment",
      "diagnostic reagent", "imaging equipment", "implant", "surgical robot", "in vitro diagnostics",
      "medical consumables", "device approval", "hospital procurement"],
     [["CT scanner", "MRI", "ultrasound", "imaging AI", "X-ray"],
      ["IVD reagent", "chemiluminescence", "molecular diagnostics", "POCT", "test kit"],
      ["coronary stent", "orthopedic implant", "artificial joint", "interventional", "consumables procurement"],
      ["rehabilitation equipment", "elderly care device", "wearable device", "remote monitoring",
       "home medical"]]),
    ("Intellectual property",
     ["intellectual property", "patent", "invention patent", "patent application", "trademark", "IP protection",
      "patent transformation", "patent licensing", "high-value patent", "technology transfer", "patent pledge",
      "IP service"],
     [["patent commercialization", "technology market", "transfer agreement", "university patent",
       "transformation income"],
      ["IP pledge financing", "IP securitization", "patent insurance", "financing amount", "IP evaluation"],
      ["infringement", "IP court", "rapid protection center", "administrative enforcement",
       "punitive damages"],
      ["standard development", "group standard", "industry standard", "standardization",
       "standard essential patent"]]),
    ("Innovation platforms",
     ["technological innovation", "innovation platform", "research institute", "high-tech enterprise",
      "talent introduction", "R&D investment", "key laboratory", "innovation chain", "scientific research",
      "achievement transformation", "innovation ecosystem", "S&T enterprise"],
     [["high-tech enterprise recognition", "tax incentive", "R&D expense deduction",
       "specialized and sophisticated", "little giant"],
      ["talent policy", "doctoral workstation", "postdoctoral station", "talent apartment", "young scientist"],
      ["engineering research center", "technology innovation center", "pilot base", "new R&D institution",
       "incubator"],
      ["venture capital", "S&T loan", "STAR Market", "industrial fund", "angel investment"]]),
    ("Coal and thermal power",
     ["coal power", "thermal power", "coal mine", "coal consumption", "power generation", "coal-fired unit",
      "energy saving", "flexibility retrofit", "power supply", "electricity price", "energy security",
      "coal chemical"],
     [["coal mine safety", "intelligent mining", "gas extraction", "safety inspection", "mining face"],
      ["ultra-low emission retrofit", "unit efficiency", "coal consumption reduction", "peak regulation",
       "boiler upgrade"],
      ["electricity market", "spot market", "long-term contract", "power trading center", "power user"],
      ["coal-to-olefins", "coal gasification", "modern coal chemical", "chemical park", "methanol"]]),
]

# Synonym groups: canonical form (as used in TOPICS) -> alternative surface forms.
SYNONYMS = {
    "new energy vehicle": ["NEV"],
    "intelligent connected vehicle": ["ICV"],
    "solid-state battery": ["all-solid-state battery"],
    "photovoltaic": ["PV"],
    "agrivoltaics": ["agri-PV"],
    "integrated circuit": ["IC"],
    "silicon carbide": ["SiC"],
    "gallium nitride": ["GaN"],
    "artificial intelligence": ["AI"],
    "large model": ["foundation model"],
    "large language model": ["LLM"],
    "innovative drug": ["novel drug"],
    "traditional Chinese medicine": ["TCM"],
    "volume-based procurement": ["centralized procurement"],
    "agricultural drone": ["plant protection UAV"],
    "VOCs": ["volatile organic compounds"],
    "industrial internet": ["IIoT"],
    "drone": ["unmanned aerial vehicle", "UAV"],
    "eVTOL": ["electric vertical takeoff aircraft"],
    "low-altitude economy": ["low-altitude industry"],
    "fuel cell": ["hydrogen fuel cell"],
    "proton exchange membrane": ["PEM"],
    "data element": ["data factor"],
    "privacy computing": ["privacy-preserving computation"],
    "NdFeB": ["neodymium magnet"],
    "in vitro diagnostics": ["IVD"],
    "intellectual property": ["IP"],
    "specialized and sophisticated": ["SRDI enterprise"],
    "coal-fired unit": ["thermal power unit"],
}

GENERAL = """development enterprise project technology province city work promote innovation industry
construction service management market system platform application research company economy growth
investment quality level support policy cooperation meeting plan implementation field product capacity
standard region government department safety efficiency measure mechanism reform demand foundation goal
achievement resource environment structure cluster chain park base scale output value revenue profit cost
price trade export import consumption finance fund capital bank loan tax subsidy award talent team expert
university school institute laboratory center association committee bureau office county town village
district zone national provincial municipal local international global domestic overseas partner customer
user consumer worker staff leader official director chairman manager engineer scientist student public
society people resident family life health education culture tourism transport logistics communication
network information digital intelligent smart green low-carbon efficient modern advanced key major
important main basic overall comprehensive sustainable high-quality rapid steady stable strong large small
medium first second third annual quarterly month quarter period stage phase process step method way model
mode path direction trend situation problem challenge opportunity risk advantage feature function role
effect impact result report survey analysis statistics indicator index rate ratio share proportion number
amount total billion-yuan increase decrease rise decline reach exceed complete start launch open hold sign
release issue approve apply organize participate visit inspect attend discuss study deploy coordinate
strengthen improve accelerate expand optimize upgrade transform integrate cultivate attract encourage guide
ensure guarantee protect solve achieve realize provide build form establish create carry-out focus adhere
deepen enhance boost drive lead serve help need require aim expect related relevant specific various
multiple next-step current future recent latest this-year last-year next-year contract agreement
order delivery supply operation maintenance equipment facility material energy water land site
area space time date schedule progress plan-period target task duty responsibility support-policy
fund-support special-fund pilot demonstration exhibition forum conference seminar training competition
ceremony signing investment-promotion business environment approval procedure registration certificate
license inspection supervision evaluation assessment acceptance audit filing notice opinion guideline
regulation rule law measure-list catalogue list scheme program initiative campaign activity event""".split()

GENERAL = [g.replace("-", " ") if g not in ("low-carbon", "high-quality", "billion-yuan") else g
           for g in GENERAL]
GENERAL = list(dict.fromkeys(GENERAL))

SYLL = ("an bai bao bei bin chang cheng chun da dong feng fu gao gu guang hai han he heng hong hua huai "
        "ji jia jin jing kang lan li lin long lu ming nan ning ping qi qing rui shan sheng shi shui tai "
        "tian wan wei wen xi xia xin xing yang yi yong yuan yun ze zhen zhong").split()

PLACE_SUFFIX = ["District", "County", "High-tech Zone", "Industrial Park", "Economic Development Zone",
                "New Area"]

COMPANY_SUFFIX = [
    ["Auto", "New Energy", "Power Battery"], ["Solar", "PV Technology"], ["Microelectronics", "Semiconductor"],
    ["Intelligence", "AI Technology"], ["Pharmaceutical", "Biotech"], ["Seed Industry", "Agritech"],
    ["Environmental", "Water Group"], ["Intelligent Equipment", "Robotics"], ["Aviation", "UAV Technology"],
    ["Hydrogen", "Hydrogen Technology"], ["Data Group", "Digital Technology"], ["New Materials", "Rare Earth"],
    ["Medical", "Medical Devices"], ["IP Services", "Technology Transfer"], ["Innovation", "Venture Capital"],
    ["Energy Group", "Coal Industry"]]

STYPES = ["GOV", "NEWS", "ENT", "ACAD", "PAT", "WECHAT"]
STYPE_NAMES = {"GOV": "Government portals", "NEWS": "News websites", "ENT": "Enterprise announcements",
               "ACAD": "Journal abstracts", "PAT": "Patent abstracts", "WECHAT": "WeChat official accounts"}
N_SOURCES = {"GOV": 8, "NEWS": 10, "ENT": 6, "ACAD": 4, "PAT": 4, "WECHAT": 4}

BOILER_TYPE = {
    "GOV": ["release date", "information source", "print this page", "close window", "font size"],
    "NEWS": ["editor in charge", "original title", "source of article", "copyright notice"],
    "ENT": ["securities code", "securities abbreviation", "board of directors", "hereby announced"],
    "ACAD": ["classification number", "document code", "article number"],
    "PAT": ["application number", "applicant", "technical field", "invention discloses", "beneficial effects",
            "embodiment"],
    "WECHAT": ["click to follow", "long press to identify", "scan the QR code", "read the original"],
}
BOILER_SRC_PATTERNS = {
    "GOV": ["{n} portal", "{n} general office", "{n} government affairs disclosure"],
    "NEWS": ["{n} Daily", "{n} news client", "{n} reporter station"],
    "ENT": ["{n} Group", "{n} securities department", "{n} investor hotline"],
    "ACAD": ["Journal of {n}", "{n} editorial department"],
    "PAT": ["{n} patent agency", "{n} agent"],
    "WECHAT": ["{n} account", "{n} editorial team", "{n} submission mailbox"],
}

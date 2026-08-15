"""Relevance rules for the golden retrieval set.

Each rule says, in code, what makes a posting relevant to one query. Rules read
the posting's **title and metadata only** -- never the description body, and
never an embedding -- so that the labels are independent of the retrieval
mechanism being measured.

Grades:

    3  exactly the role asked for
    2  clearly adjacent; a reasonable person would want to see it
    1  plausible but a stretch
    0  irrelevant (omitted from the output)

Two query classes are deliberately included and are the most informative ones:

* **sparse** -- one or two relevant postings exist. Tests whether the top result
  is right rather than whether six roughly-right ones were returned.
* **empty** -- nothing relevant exists. The correct behaviour is to say so. A
  system that always returns six postings scores identically to a good one on
  every other query and fails badly here.

See `scripts/curate_golden.py` for the methodology and its known bias.
"""

from __future__ import annotations

import re
from typing import Any

from careerlens.domain.models import JobPosting, Seniority, WorkMode


def _t(posting: JobPosting) -> str:
    return posting.title.lower()


def _any(text: str, *patterns: str) -> bool:
    return any(re.search(p, text) for p in patterns)


# --------------------------------------------------------------------------- #
def _t_field(value: str) -> str:
    return (value or "").lower()


def _sre(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\bsite reliability\b", r"\bsre\b"):
        return 3
    if _any(title, r"\bdevops\b", r"\bplatform engineer\b"):
        return 2
    if _any(title, r"\bperformance tester\b", r"\bcloud engineer\b"):
        return 1
    return 0


def _remote_ml(p: JobPosting) -> int:
    title = _t(p)
    is_ml = _any(title, r"machine learning", r"\bml\b", r"\bai\b")
    if not is_ml:
        return 0
    # Remote is the constraint being tested, so it drives the grade.
    if p.work_mode is WorkMode.REMOTE or "remote" in title:
        return 3
    return 1


def _senior_data_eng(p: JobPosting) -> int:
    title = _t(p)
    if not _any(title, r"data engineer", r"data architect", r"\barchitect, data\b"):
        return 0
    if _any(title, r"\bsenior\b", r"\bsr\.?\b", r"\blead\b", r"\bprincipal\b"):
        return 3
    if p.seniority in {Seniority.SENIOR, Seniority.LEAD}:
        return 2
    return 1


def _new_grad(p: JobPosting) -> int:
    title = _t(p)
    if _any(
        title,
        r"new grad",
        r"recent grad",
        r"university graduate",
        r"-graduate\b",
        r"entry.level",
        r"entry level",
        r"early career",
        r"\bjunior\b",
    ):
        return 3
    if _any(title, r"\bsoftware engineer i\b", r"\bengineer i\b") or (
        p.seniority is Seniority.ENTRY and "software engineer" in title
    ):
        return 2
    if _any(title, r"\bintern\b", r"\binternship\b"):
        return 1
    return 0


def _nlp(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\bnlp\b", r"natural language"):
        return 3
    # Reviewed down from an earlier draft that graded every "Machine Learning
    # Engineer" as a 1. That made 38 of the corpus's ~30 ML postings count as
    # partially relevant to an NLP query, which inflated precision@5 to the
    # point of meaninglessness -- the retriever could return any ML role and
    # score. Only deep-learning titles, which genuinely overlap, remain.
    if _any(title, r"deep learning"):
        return 1
    return 0


def _kubernetes_devops(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\bdevops\b"):
        return 3 if _any(title, r"kubernetes", r"\bk8s\b") else 2
    if _any(title, r"site reliability", r"\bsre\b"):
        return 2
    if _any(title, r"cloud.*engineer", r"docker", r"rancher"):
        return 1
    return 0


def _cpp(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"c\+\+"):
        return 3
    if _any(title, r"embedded software", r"software architect"):
        return 1
    return 0


def _frontend(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"front.?end", r"\breact\b", r"\bui\b", r"ux/ui"):
        return 3
    if _any(title, r"full.?stack", r"web developer", r"javascript"):
        return 2
    if _any(title, r"\bmobile\b", r"\bandroid\b"):
        return 1
    return 0


def _bioinformatics(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"bioinformatic", r"biological data", r"computational biolog"):
        return 3
    if _any(title, r"\bbiomechanic", r"postdoctoral", r"biotic stress"):
        return 2
    return 0


def _nurse(p: JobPosting) -> int:
    """Sparse case: the corpus is a tech scrape and holds exactly one."""
    title = _t(p)
    if _any(title, r"registered nurse", r"\brn\b"):
        return 3
    return 0


def _quantum(p: JobPosting) -> int:
    """Empty case: nothing in this corpus is a quantum computing role."""
    return 0


def _qa(p: JobPosting) -> int:
    title = _t(p)
    if _any(
        title,
        r"\bqa\b",
        r"\bsdet\b",
        r"quality engineer",
        r"\bin test\b",
        r"test engineer",
        r"\btester\b",
    ):
        return 3
    if _any(title, r"validation", r"verification"):
        return 2
    return 0


def _apple(p: JobPosting) -> int:
    """Company-constrained query: tests whether metadata terms are honoured."""
    if p.company.lower().strip() == "apple":
        return 3 if "engineer" in _t(p) else 2
    return 0


def _mobile(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\bandroid\b", r"\bios\b", r"\bmobile\b", r"react native"):
        return 3
    if _any(title, r"front.?end"):
        return 1
    return 0


def _staff_plus_ml(p: JobPosting) -> int:
    title = _t(p)
    is_ml = _any(title, r"machine learning", r"\bml\b")
    if not is_ml:
        return 0
    if _any(
        title,
        r"\bprincipal\b",
        r"\bstaff\b",
        r"\blead\b",
        r"\bmanager\b",
        r"\bdirector\b",
        r"\bhead\b",
    ):
        return 3
    if _any(title, r"\bsenior\b", r"\bsr\.?\b"):
        return 2
    return 0


def _salesforce(p: JobPosting) -> int:
    title = _t(p)
    company = p.company.lower()
    if "salesforce" in title:
        return 3
    if "salesforce" in company:
        return 2
    if _any(title, r"\bpega\b", r"servicenow", r"\bsap\b", r"workday"):
        return 1
    return 0


def _aws_data(p: JobPosting) -> int:
    title = _t(p)
    is_data = _any(title, r"data engineer", r"big data", r"data lake")
    if is_data and _any(title, r"\baws\b", r"\bcloud\b", r"\bazure\b", r"\bgcp\b"):
        return 3
    if is_data:
        return 2
    if _any(title, r"\baws\b"):
        return 1
    return 0


def _security(p: JobPosting) -> int:
    title = _t(p)
    if _any(
        title,
        r"security engineer",
        r"cybersecurity",
        r"\bisse\b",
        r"information system security",
        r"platform security",
    ):
        return 3
    if _any(title, r"\bsecurity\b", r"intelligence analyst"):
        return 2
    return 0


def _internship(p: JobPosting) -> int:
    title = _t(p)
    if (
        _any(title, r"\bintern\b", r"\binternship\b")
        or p.seniority is Seniority.INTERNSHIP
    ):
        return 3
    if _any(title, r"new grad", r"university graduate", r"early career"):
        return 1
    return 0


def _analytics_bi(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\btableau\b", r"business intelligence", r"\bbi\b"):
        return 3
    if _any(title, r"analytics", r"data analyst", r"analyst"):
        return 2
    return 0


def _fintech_ds(p: JobPosting) -> int:
    """Domain-constrained: data science at a financial-services employer."""
    title = _t(p)
    is_ds = _any(title, r"data scientist", r"data science", r"quantitative")
    if not is_ds:
        return 0
    finance = (
        "citi",
        "capital group",
        "fidelity",
        "geico",
        "morgan stanley",
        "visa",
        "paypal",
        "square",
        "edward jones",
        "pagaya",
        "zip co",
        "kraken",
        "jobs via efinancialcareers",
        "chubb",
        "hpone",
        "iso",
    )
    company = p.company.lower()
    # Binary on purpose. An earlier draft graded every other data-science role
    # as a 1, which made 75 of the corpus's ~90 data-science postings partially
    # relevant and turned the employer constraint -- the actual thing being
    # tested -- into noise.
    return 3 if any(name in company for name in finance) else 0


def _embedded(p: JobPosting) -> int:
    """Sparse case: few embedded/firmware roles in a corpus of web and data jobs."""
    title = _t(p)
    if _any(title, r"\bembedded\b", r"\bfirmware\b"):
        return 3
    if _any(title, r"hardware", r"circuit", r"\bnvme\b", r"signal software"):
        return 2
    return 0


def _underwater_welding(p: JobPosting) -> int:
    """Empty case: an entirely out-of-domain trade."""
    return 0


# --------------------------------------------------------------------------- #
# Second batch. Added to raise statistical power: at 23 queries a single case
# flipping moved a macro-averaged metric by roughly 5%, which limited how
# tightly the regression gate could be set. These extend coverage into query
# shapes the first batch did not exercise -- language ecosystems, employer
# class, domain verticals, and constraints that are not in any metadata field.
# --------------------------------------------------------------------------- #
def _java(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\bjava\b(?!script)", r"\bspring\b", r"\bhibernate\b"):
        return 3
    if _any(title, r"full.?stack", r"back.?end"):
        return 1
    return 0


def _dotnet(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\.net", r"\bc#\b", r"\bcsharp\b", r"\basp\b"):
        return 3
    if _any(title, r"\bsalesforce\b", r"\bsap\b"):
        return 1
    return 0


def _new_york(p: JobPosting) -> int:
    """Location as the primary constraint."""
    location = _t_field(p.location)
    if _any(location, r"new york", r"\bnyc\b", r"manhattan", r"brooklyn"):
        return 3
    if _any(location, r"\bnj\b", r"new jersey", r"stamford", r"trumbull"):
        return 1
    return 0


def _clearance(p: JobPosting) -> int:
    """Sparse: security-clearance roles in a mostly-commercial corpus."""
    title = _t(p)
    if _any(title, r"ts/sci", r"\bpoly\b", r"\bclearance\b", r"\bctj\b"):
        return 3
    company = p.company.lower()
    if any(
        name in company
        for name in ("booz allen", "lockheed", "bae systems", "abacus", "smartronix")
    ):
        return 2
    return 0


def _healthcare(p: JobPosting) -> int:
    """Domain constraint carried by the employer, not by any metadata field."""
    company = p.company.lower()
    healthcare = (
        "medtronic",
        "abbott",
        "mount sinai",
        "children's hospital",
        "upmc",
        "iqvia",
        "centria",
        "evry health",
        "autonomous healthcar",
        "pfizer",
        "eqrx",
        "premier research",
        "roivant",
        "certara",
        "illumina",
    )
    if any(name in company for name in healthcare):
        return 3
    title = _t(p)
    if _any(title, r"medical device", r"bioinformatic", r"biological", r"clinical"):
        return 3
    if _any(title, r"\bnurse\b", r"health"):
        return 2
    return 0


def _architect(p: JobPosting) -> int:
    title = _t(p)
    if _any(title, r"\barchitect\b"):
        return 3
    if _any(title, r"\bprincipal\b", r"\bstaff\b", r"systems engineer"):
        return 1
    return 0


def _recruiting(p: JobPosting) -> int:
    """Sparse: non-engineering roles in an engineering corpus."""
    title = _t(p)
    if _any(title, r"\brecruit", r"talent acquisition", r"\bsourcing\b"):
        return 3
    if _any(title, r"\bhr\b", r"people data", r"human resources"):
        return 2
    return 0


def _aerospace(p: JobPosting) -> int:
    company = p.company.lower()
    if any(n in company for n in ("spacex", "tesla", "aurora", "lockheed", "bae")):
        return 3
    title = _t(p)
    if _any(title, r"spacecraft", r"autonomy", r"robotics", r"vehicle engineering"):
        return 3
    if _any(title, r"automotive", r"embedded"):
        return 1
    return 0


def _product_manager(p: JobPosting) -> int:
    """Sparse: a corpus of engineering roles holds few PM postings."""
    title = _t(p)
    if _any(title, r"product manager", r"product owner"):
        return 3
    if _any(title, r"\bproject manager\b", r"program manager", r"\bmanager,"):
        return 1
    return 0


def _scala(p: JobPosting) -> int:
    """Empty: no Scala or functional-programming roles in this corpus.

    Phrased so individual tokens ("engineer", "programming") still appear
    widely, which is what makes it a real test rather than a token miss.
    """
    return 0


def _entry_data_analyst(p: JobPosting) -> int:
    title = _t(p)
    is_analyst = _any(title, r"data analyst", r"\banalyst\b", r"analytics")
    if not is_analyst:
        return 0
    if p.seniority in {Seniority.ENTRY, Seniority.INTERNSHIP} or _any(
        title, r"\bjunior\b", r"entry"
    ):
        return 3
    if p.seniority is Seniority.ASSOCIATE:
        return 2
    return 1


def _big_tech(p: JobPosting) -> int:
    """Employer-class constraint that no metadata field encodes."""
    company = p.company.lower().strip()
    big = (
        "apple",
        "amazon",
        "microsoft",
        "google",
        "facebook",
        "instagram",
        "linkedin",
        "twitter",
        "airbnb",
        "uber",
        "tiktok",
        "netflix",
        "adobe",
        "salesforce",
        "oracle",
        "square",
        "doordash",
        "github",
    )
    return 3 if any(company == n or company.startswith(n) for n in big) else 0


def _consulting(p: JobPosting) -> int:
    company = p.company.lower()
    firms = (
        "deloitte",
        "accenture",
        "kpmg",
        "slalom",
        "captech",
        "perficient",
        "infosys",
        "cognizant",
        "booz allen",
        "ippon",
        "aditi",
        "collabera",
    )
    return 3 if any(name in company for name in firms) else 0


def _internship_or_new_grad_engineering(p: JobPosting) -> int:
    """Overlaps q004 and q020 deliberately.

    Two queries whose relevant sets intersect are a useful check that ranking is
    driven by the query rather than by a per-posting prior.
    """
    title = _t(p)
    if not _any(title, r"software engineer", r"engineer", r"developer"):
        return 0
    if _any(
        title, r"\bintern\b", r"new grad", r"recent grad", r"graduate", r"early career"
    ):
        return 3
    # Reviewed down from `seniority in {ENTRY, INTERNSHIP}`, which graded 49
    # postings as partially relevant -- more than a tenth of the corpus -- and
    # made precision@5 trivially high for any retriever that returned junior
    # engineering roles at all. Only explicitly entry-titled roles remain.
    if _any(title, r"\bjunior\b", r"\bentry.level\b", r"\bengineer i\b"):
        return 2
    return 0


def _underwater_basket(p: JobPosting) -> int:
    """Empty, and adversarially phrased.

    Every token here ("senior", "engineer", "team", "lead") is common in the
    corpus. Only the combination is meaningless, so a system matching on token
    overlap alone will confidently return results.
    """
    return 0


# --------------------------------------------------------------------------- #
QUERY_RULES: list[dict[str, Any]] = [
    {
        "query_id": "q001",
        "query": "site reliability engineer",
        "category": "normal",
        "notes": "Densest cluster in the corpus (~30 postings). Baseline case.",
        "grade": _sre,
    },
    {
        "query_id": "q002",
        "query": "remote machine learning engineer",
        "category": "filtered",
        "notes": "Constraint (remote) plus role. Tests that the filter narrows "
        "rather than empties the result.",
        "grade": _remote_ml,
    },
    {
        "query_id": "q003",
        "query": "senior data engineer with python and streaming experience",
        "category": "normal",
        "notes": "Long natural-language query with a seniority signal.",
        "grade": _senior_data_eng,
    },
    {
        "query_id": "q004",
        "query": "entry level software engineering roles for new graduates",
        "category": "normal",
        "notes": "Seniority at the opposite end of the ladder from q003.",
        "grade": _new_grad,
    },
    {
        "query_id": "q005",
        "query": "NLP natural language processing",
        "category": "sparse",
        "notes": "Acronym plus expansion. Few exact matches; tests precision at "
        "rank 1 rather than recall.",
        "grade": _nlp,
    },
    {
        "query_id": "q006",
        "query": "kubernetes devops engineer",
        "category": "normal",
        "notes": "Exact technology token. The case where BM25 should beat dense.",
        "grade": _kubernetes_devops,
    },
    {
        "query_id": "q007",
        "query": "C++ software engineer",
        "category": "sparse",
        "notes": "Punctuation-bearing token that naive tokenisation destroys.",
        "grade": _cpp,
    },
    {
        "query_id": "q008",
        "query": "frontend react developer",
        "category": "normal",
        "grade": _frontend,
    },
    {
        "query_id": "q009",
        "query": "data scientist at a bank or financial services company",
        "category": "normal",
        "notes": "Employer-domain constraint that is not in any metadata field, "
        "so it can only be satisfied semantically.",
        "grade": _fintech_ds,
    },
    {
        "query_id": "q010",
        "query": "bioinformatics computational biology data scientist",
        "category": "sparse",
        "grade": _bioinformatics,
    },
    {
        "query_id": "q011",
        "query": "registered nurse position",
        "category": "sparse",
        "notes": "Exactly one relevant posting in a tech corpus. Fails loudly if "
        "the retriever pads with plausible-looking engineering roles.",
        "grade": _nurse,
    },
    {
        "query_id": "q012",
        "query": "quantum computing research scientist",
        "category": "empty",
        "notes": "No relevant posting exists. Correct behaviour is to say so. "
        "Every metric should be 0 and the generated answer should set "
        "insufficient_context.",
        "grade": _quantum,
    },
    {
        "query_id": "q013",
        "query": "QA automation test engineer selenium",
        "category": "normal",
        "grade": _qa,
    },
    {
        "query_id": "q014",
        "query": "software engineering jobs at Apple",
        "category": "normal",
        "notes": "Company name as the primary constraint.",
        "grade": _apple,
    },
    {
        "query_id": "q015",
        "query": "android mobile app developer",
        "category": "sparse",
        "grade": _mobile,
    },
    {
        "query_id": "q016",
        "query": "principal or staff level machine learning leadership role",
        "category": "normal",
        "notes": "Seniority plus domain; tests that seniority terms survive "
        "into ranking rather than only into filters.",
        "grade": _staff_plus_ml,
    },
    {
        "query_id": "q017",
        "query": "salesforce platform developer",
        "category": "sparse",
        "grade": _salesforce,
    },
    {
        "query_id": "q018",
        "query": "AWS cloud data engineer big data",
        "category": "normal",
        "grade": _aws_data,
    },
    {
        "query_id": "q019",
        "query": "cybersecurity and application security engineer",
        "category": "normal",
        "grade": _security,
    },
    {
        "query_id": "q020",
        "query": "summer internship for students",
        "category": "sparse",
        "grade": _internship,
    },
    {
        "query_id": "q021",
        "query": "tableau business intelligence analytics",
        "category": "normal",
        "grade": _analytics_bi,
    },
    {
        "query_id": "q022",
        "query": "embedded systems firmware engineer",
        "category": "sparse",
        "grade": _embedded,
    },
    {
        "query_id": "q023",
        "query": "underwater welding certification required",
        "category": "empty",
        "notes": "Second empty case, phrased so that individual tokens "
        "('required', 'certification') still appear across the corpus. "
        "Tests that partial token overlap does not manufacture a match.",
        "grade": _underwater_welding,
    },
    {
        "query_id": "q024",
        "query": "java spring backend developer",
        "category": "normal",
        "grade": _java,
    },
    {
        "query_id": "q025",
        "query": ".NET and C# software engineer",
        "category": "sparse",
        "notes": "Punctuation-heavy tokens (.net, c#) that naive tokenisation loses.",
        "grade": _dotnet,
    },
    {
        "query_id": "q026",
        "query": "engineering roles in New York City",
        "category": "normal",
        "notes": "Location as the primary constraint rather than the role.",
        "grade": _new_york,
    },
    {
        "query_id": "q027",
        "query": "roles requiring a TS/SCI security clearance",
        "category": "sparse",
        "grade": _clearance,
    },
    {
        "query_id": "q028",
        "query": "healthcare and medical device engineering positions",
        "category": "normal",
        "notes": "Domain constraint carried by the employer, not by metadata.",
        "grade": _healthcare,
    },
    {
        "query_id": "q029",
        "query": "solutions architect or technical architect",
        "category": "normal",
        "grade": _architect,
    },
    {
        "query_id": "q030",
        "query": "recruiting and talent acquisition roles",
        "category": "sparse",
        "notes": "Non-engineering role in an engineering corpus.",
        "grade": _recruiting,
    },
    {
        "query_id": "q031",
        "query": "aerospace robotics and autonomous vehicle engineering",
        "category": "normal",
        "grade": _aerospace,
    },
    {
        "query_id": "q032",
        "query": "product manager positions",
        "category": "sparse",
        "grade": _product_manager,
    },
    {
        "query_id": "q033",
        "query": "scala functional programming engineer",
        "category": "empty",
        "notes": "No Scala roles exist. Individual tokens are common, so token "
        "overlap alone would manufacture matches.",
        "grade": _scala,
    },
    {
        "query_id": "q034",
        "query": "entry level data analyst",
        "category": "normal",
        "notes": "Seniority plus a role that overlaps the data-science cluster.",
        "grade": _entry_data_analyst,
    },
    {
        "query_id": "q035",
        "query": "jobs at large technology companies",
        "category": "normal",
        "notes": "Employer-class constraint that no metadata field encodes; only "
        "satisfiable semantically or lexically by company name.",
        "grade": _big_tech,
    },
    {
        "query_id": "q036",
        "query": "consulting firm technology roles",
        "category": "normal",
        "grade": _consulting,
    },
    {
        "query_id": "q037",
        "query": "software engineering internships and new graduate programmes",
        "category": "normal",
        "notes": "Deliberately overlaps q004 and q020 -- intersecting relevant "
        "sets check that ranking follows the query, not a per-posting prior.",
        "grade": _internship_or_new_grad_engineering,
    },
    {
        "query_id": "q038",
        "query": (
            "senior engineer to lead a team building underwater basket weaving systems"
        ),
        "category": "empty",
        "notes": "Adversarial empty case: every token is common in the corpus and "
        "only the combination is meaningless.",
        "grade": _underwater_basket,
    },
]

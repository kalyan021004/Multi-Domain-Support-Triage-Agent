import re

COMPANY_KEYWORDS: dict[str, list[str]] = {
    "HackerRank": [
        "hackerrank", "assessment", "coding test", "coding challenge",
        "test link", "proctoring", "recruiter", "candidate", "submission",
        "plagiarism", "leaderboard", "screen", "interview", "contest",
        "certificate", "hiring", "talent"
    ],
    "Claude": [
        "claude", "anthropic", "workspace", "team plan", "pro plan",
        "claude api", "model", "prompt", "context window", "hallucination",
        "claude.ai", "subscription", "token", "artifact", "conversation",
        "claude 3", "claude 4", "sonnet", "opus", "haiku"
    ],
    "Visa": [
        "visa", "credit card", "debit card", "transaction", "payment",
        "refund", "chargeback", "fraud", "unauthorized charge",
        "card declined", "card blocked", "contactless", "chip",
        "merchant", "dispute", "billing", "statement", "cvv",
        "card number", "bank", "atm", "pos"
    ],
}

HIGH_RISK_KEYWORDS: list[str] = [
    "fraud", "stolen", "unauthorized", "hacked", "identity theft",
    "account compromised", "chargeback", "dispute", "legal action",
    "lawsuit", "data breach", "phishing", "scam", "extortion",
    "threatening", "locked out", "cannot access", "emergency",
    "life threatening",
]

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip())

def detect_company(ticket: dict) -> str:
    explicit = str(ticket.get("company", "")).strip()

    if explicit.lower() not in ("none", "null", "nan", "", "unknown"):
        for known in ("HackerRank", "Claude", "Visa"):
            if explicit.lower() == known.lower():
                return known

    text = _clean(
        str(ticket.get("issue",   "")) + " " +
        str(ticket.get("subject", ""))
    )

    scores: dict[str, int] = {c: 0 for c in COMPANY_KEYWORDS}

    for company, keywords in COMPANY_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                weight = 2 if " " in kw else 1
                scores[company] += weight

    best  = max(scores, key=lambda c: scores[c])
    if scores[best] == 0:
        return "Unknown"
    return best

def is_high_risk(ticket: dict) -> bool:
    text = _clean(
        str(ticket.get("issue",   "")) + " " +
        str(ticket.get("subject", ""))
    )
    for kw in HIGH_RISK_KEYWORDS:
        if kw in text:
            return True
    return False
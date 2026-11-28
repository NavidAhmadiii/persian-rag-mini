from store import retrieve

GOLDEN = [
    ("پایتخت ایران کجاست؟", ["تهران"]),
    ("چه کسی نویسنده کتاب «سووشون» است؟", ["سیمین دانشور"]),
    ("چه کسی نویسنده کتاب «بوف کور» است؟", ["صادق هدایت"]),
    ("چه کسی نویسنده کتاب «کلیدر» است؟", ["محمود دولت‌آبادی"]),
    ("چه کسی شاهنامه را سروده است؟", ["فردوسی"]),
    ("چه کسی منظومه «لیلی و مجنون» را سروده است؟", ["نظامی"]),
    ("چه کسی مجموعه «صدای پای آب» را سروده است؟", ["سهراب سپهری"]),
]


def evaluate(golden: list[tuple[str, list[str]]] = GOLDEN, k: int = 5) -> dict:
    hits = 0
    for query, expected_terms in golden:
        res = retrieve(query, top_k=k)
        docs = res["documents"][0]

        if any(all(t in d for t in expected_terms) for d in docs):
            hits += 1

    return {
        "n": len(golden),
        "k": k,
        "hit_rate": hits / len(golden) if golden else 0.0,
    }

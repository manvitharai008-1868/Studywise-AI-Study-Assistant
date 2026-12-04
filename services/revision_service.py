from datetime import datetime, timedelta, timezone
import math


REVISION_RATINGS = {
    "again": 1,
    "hard": 3,
    "good": 4,
    "easy": 5,
}


def schedule_next_review(
    rating: str,
    *,
    interval_days: int,
    repetitions: int,
    ease_factor: float,
    now: datetime | None = None,
) -> dict:
    if rating not in REVISION_RATINGS:
        raise ValueError("Choose Again, Hard, Good, or Easy.")
    if (
        not isinstance(interval_days, int)
        or isinstance(interval_days, bool)
        or interval_days < 0
        or not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 0
        or not isinstance(ease_factor, (int, float))
        or isinstance(ease_factor, bool)
        or ease_factor < 1.3
    ):
        raise ValueError("The saved revision schedule is invalid.")

    quality = REVISION_RATINGS[rating]
    next_ease = max(
        1.3,
        float(ease_factor)
        + 0.1
        - (5 - quality) * (0.08 + (5 - quality) * 0.02),
    )
    if quality < 3:
        next_repetitions = 0
        next_interval = 1
    else:
        next_repetitions = repetitions + 1
        if quality == 3 or next_repetitions == 1:
            next_interval = 1
        elif next_repetitions == 2:
            next_interval = 6
        else:
            next_interval = max(1, math.ceil(interval_days * next_ease))

    current_time = now or datetime.now(timezone.utc).replace(tzinfo=None)
    if current_time.tzinfo is not None:
        current_time = current_time.astimezone(timezone.utc).replace(tzinfo=None)
    due_at = (current_time + timedelta(days=next_interval)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    return {
        "quality": quality,
        "interval_days": next_interval,
        "repetitions": next_repetitions,
        "ease_factor": round(next_ease, 2),
        "due_at": due_at,
        "learner_status": "understood" if quality >= 4 else "needs_practice",
    }

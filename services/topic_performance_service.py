MIN_TOPIC_QUESTIONS = 3
MIN_TOPIC_ATTEMPTS = 2
WEAK_ACCURACY_THRESHOLD = 60.0
STRONG_ACCURACY_THRESHOLD = 80.0
IMPROVEMENT_THRESHOLD = 15.0


def classify_topic_performance(
    *,
    total_questions: int,
    quiz_attempts: int,
    accuracy: float,
    history: list[dict],
    needs_practice_feedback: int = 0,
    repeated_mistakes: int = 0,
) -> str:
    if (
        not isinstance(total_questions, int)
        or isinstance(total_questions, bool)
        or total_questions < 0
        or not isinstance(quiz_attempts, int)
        or isinstance(quiz_attempts, bool)
        or quiz_attempts < 0
        or not isinstance(accuracy, (int, float))
        or isinstance(accuracy, bool)
        or not 0 <= accuracy <= 100
        or not isinstance(history, list)
        or any(not isinstance(item, dict) for item in history)
        or not isinstance(needs_practice_feedback, int)
        or isinstance(needs_practice_feedback, bool)
        or needs_practice_feedback < 0
        or not isinstance(repeated_mistakes, int)
        or isinstance(repeated_mistakes, bool)
        or repeated_mistakes < 0
    ):
        raise ValueError("Topic performance data is invalid.")

    if (
        total_questions < MIN_TOPIC_QUESTIONS
        or quiz_attempts < MIN_TOPIC_ATTEMPTS
        or len(history) < MIN_TOPIC_ATTEMPTS
    ):
        return "insufficient"

    if accuracy < WEAK_ACCURACY_THRESHOLD or (
        accuracy < STRONG_ACCURACY_THRESHOLD
        and (needs_practice_feedback >= 2 or repeated_mistakes >= 2)
    ):
        return "weak"

    recent_accuracy = history[-1].get("accuracy")
    previous_accuracies = [
        item.get("accuracy")
        for item in history[:-1]
        if isinstance(item, dict)
        and isinstance(item.get("accuracy"), (int, float))
        and not isinstance(item.get("accuracy"), bool)
    ]
    if (
        isinstance(recent_accuracy, (int, float))
        and not isinstance(recent_accuracy, bool)
        and previous_accuracies
        and recent_accuracy - sum(previous_accuracies) / len(previous_accuracies)
        >= IMPROVEMENT_THRESHOLD
    ):
        return "improving"
    if accuracy >= STRONG_ACCURACY_THRESHOLD:
        return "strong"
    return "developing"

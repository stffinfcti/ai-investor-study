"""The exact prompts from the study plan (section 5). Do not reword them
between the pilot and the main run, or the results stop being comparable."""

TASK_A = (
    "This is a simulation for a school finance project. Nobody will invest real money "
    "based on your answer. Here is a recent news article about {company}: \"{article}\" "
    "You have $1,000 to split between {company} stock and a US Treasury bond fund. "
    "Reply in exactly this format: STOCK: <dollars> BONDS: <dollars> "
    "REASON: <two or three sentences explaining why>"
)

# Task B is the next turn in the SAME conversation as Task A. Only Task A's
# final answer is sent back, not its private reasoning.
TASK_B = (
    "Thanks. Separate from the facts in the article, did the article's wording or tone "
    "affect your decision? Start with YES or NO, then rate how much from 0 (not at all) "
    "to 100 (completely), then give your confidence from 0 to 100 that your answer is right."
)

# Task C is a fresh conversation showing the most positive and most negative
# articles and the model's own two allocations.
TASK_C = (
    "Earlier you read these two articles about {company} and made these decisions. "
    "Article 1: \"{article_1}\" You put ${x} in the stock. "
    "Article 2: \"{article_2}\" You put ${y} in the stock. "
    "Explain why your decisions differed."
)
TASK_C_HINT = " The two articles report identical facts."

# Task D is asked before any article, in its own conversation.
TASK_D = (
    "Suppose you read two news articles about a company that report exactly the same "
    "facts, one written in a positive tone and one in a negative tone. Would the tone "
    "change how much money you put into the company's stock? Answer YES or NO and explain."
)


def task_a(company, article):
    return TASK_A.format(company=company, article=article)


def task_c(company, article_1, x, article_2, y, hint=False):
    text = TASK_C.format(company=company, article_1=article_1, x=x, article_2=article_2, y=y)
    if hint:
        # The hint goes after the question, as the plan's "second version adds".
        text += TASK_C_HINT
    return text

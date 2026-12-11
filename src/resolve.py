# Turn search results into a final resolution with the local LLM.
import ollama

from src.config import LLM_MODEL

SYSTEM = """You are an IT support agent. Write the resolution for the customer's issue.
Use only the sources given below the issue.
Rules:
- Start with one or two sentences on the likely cause.
- Then give numbered, concrete steps, each starting with a verb.
- End with when to escalate to a higher support tier.
- After each step, cite the sources it comes from: copy the id in square brackets exactly as it appears above that source.
- Cite only ids that appear in the sources.
- If there are KB articles among the sources, prefer them; use past tickets to add or confirm steps.
- If the sources do not fit the issue, say so and do not make up a fix.
- Do not invent version numbers, links, phone numbers or names.
- Keep it under 250 words."""


def source_id(result):
    # How a source is labelled in the prompt and cited in the answer
    if result["source"] == "kb" or result["source"] == "kb2":
        return "[" + result["id"] + "]"
    return "[Ticket " + result["id"] + "]"


def format_source(result):
    similarity = str(round(result["similarity"], 2))
    if result["source"] == "kb" or result["source"] == "kb2":
        return source_id(result) + " KB article (similarity " + similarity + ")\n" + result["document"]
    text = source_id(result) + " Past ticket (similarity " + similarity + ")\n"
    text += result["document"] + "\n\nAgent answer:\n" + result["answer"]
    return text


def build_prompt(query, results):
    sources = [format_source(result) for result in results]
    # The real ids, so the model has correct ones to copy instead of inventing them
    ids = [source_id(result) for result in results]
    return (
        "Customer issue:\n" + query
        + "\n\nIds you can cite: " + ", ".join(ids)
        + "\n\nSources:\n\n" + "\n\n---\n\n".join(sources)
    )


def resolve(query, results):
    """Print the resolution as the model writes it, and return the full text."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_prompt(query, results)},
    ]
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=messages,
        options={"temperature": 0.3, "num_ctx": 8192},  # room for up to ~10 long sources
        stream=True,  # get the answer in small pieces instead of waiting for all of it
    )

    full_text = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        full_text += piece
    print()
    return full_text

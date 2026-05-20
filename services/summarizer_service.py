from openai import OpenAI


def summarize_text(text: str, api_key: str, model: str, max_chars: int = 12000) -> str:
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        return "No extractable text found in the document."

    trimmed_text = cleaned_text[:max_chars]
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You summarize business and technical documents clearly and accurately.",
            },
            {
                "role": "user",
                "content": (
                    "Summarize the following document in 5 to 10 sentences. "
                    "Focus on key points, purpose, and notable details.\n\n"
                    f"Document Text:\n{trimmed_text}"
                ),
            },
        ],
        temperature=0.2,
    )

    summary = response.choices[0].message.content.strip()
    return summary if summary else "Summary could not be generated."

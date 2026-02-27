from functools import lru_cache

from transformers import pipeline


@lru_cache(maxsize=1)
def _get_generator():
    return pipeline("text-generation", model="distilgpt2")


def generate_text(prompt: str, temperature: float = 0.8, max_new_tokens: int = 100) -> str:
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return ""

    text_generator = _get_generator()
    outputs = text_generator(
        cleaned_prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        num_return_sequences=1,
        pad_token_id=text_generator.tokenizer.eos_token_id,
    )
    return outputs[0]["generated_text"].strip()


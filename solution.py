"""
Day 1 — LLM API Foundation
AICB-P1: AI Practical Competency Program, Phase 1

Instructions:
    1. Fill in every section marked with TODO.
    2. Do NOT change function signatures.
    3. Copy this file to solution/solution.py when done.
    4. Run: pytest tests/ -v
"""

import os
import time
from typing import Any, Callable
from google import genai
import time
from google.genai import types
from dotenv import load_dotenv
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
# ---------------------------------------------------------------------------
# Estimated costs per 1K OUTPUT tokens (USD) — update if pricing changes
# ---------------------------------------------------------------------------
COST_PER_1K_OUTPUT_TOKENS = {
    "gemini-3-flash-preview": 0.010,
    "gemini-3.1-flash-lite-preview": 0.0006,
}

GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_MINI_MODEL = "gemini-3.1-flash-lite-preview"
# ---------------------------------------------------------------------------
# Task 1 — Call Gemini
# ---------------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = GEMINI_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call the OpenAI Chat Completions API and return the response text + latency.

    Args:
        prompt:      The user message to send.
        model:       The OpenAI model to use (default: gpt-4o).
        temperature: Sampling temperature (0.0 – 2.0).
        top_p:       Nucleus sampling threshold.
        max_tokens:  Maximum number of tokens to generate.

    Returns:
        A tuple of (response_text: str, latency_seconds: float).

    Hint:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    """
    # TODO: import OpenAI, create client, call chat.completions.create,
    #       measure start/end time, return (response_text, latency)
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature= temperature,
            top_p= top_p,
            max_output_tokens= max_tokens)
    )
    end = time.perf_counter() - start
    return (response.text, end)  # Replace 0.0 with actual latency measurement
    raise NotImplementedError("Implement call_openai")


# ---------------------------------------------------------------------------
# Task 2 — Call GPT-4o-mini
# ---------------------------------------------------------------------------
def call_openai_mini(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call the OpenAI Chat Completions API using gpt-4o-mini and return the
    response text + latency.

    Args:
        prompt:      The user message to send.
        temperature: Sampling temperature (0.0 – 2.0).
        top_p:       Nucleus sampling threshold.
        max_tokens:  Maximum number of tokens to generate.

    Returns:
        A tuple of (response_text: str, latency_seconds: float).

    Hint:
        Reuse call_openai() by passing model=OPENAI_MINI_MODEL.
    """
    # TODO: call call_openai with model=OPENAI_MINI_MODEL
    
    return call_openai(prompt, model=GEMINI_MINI_MODEL, temperature=temperature, top_p=top_p, max_tokens=max_tokens)  # Replace 0.0 with actual latency measurement
    raise NotImplementedError("Implement call_openai_mini")


# ---------------------------------------------------------------------------
# Task 3 — Compare GPT-4o vs GPT-4o-mini
# ---------------------------------------------------------------------------
def compare_models(prompt: str) -> dict:
    """
    Call both gpt-4o and gpt-4o-mini with the same prompt and return a
    comparison dictionary.

    Args:
        prompt: The user message to send to both models.

    Returns:
        A dict with keys:
            - "gpt4o_response":      str
            - "mini_response":       str
            - "gpt4o_latency":       float
            - "mini_latency":        float
            - "gpt4o_cost_estimate": float  (estimated USD for the response)

    Hint:
        Cost estimate = (len(response.split()) / 0.75) / 1000 * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]
        (0.75 words ≈ 1 token is a rough approximation)
    """
    # TODO: call call_openai and call_openai_mini, assemble and return the dict
    resp_big, lat_big = call_openai(prompt, model=GEMINI_MODEL)
    resp_mini, lat_mini = call_openai(prompt, model=GEMINI_MINI_MODEL)
    cost_estimate = (len(resp_big.split()) / 0.75) / 1000 * COST_PER_1K_OUTPUT_TOKENS[GEMINI_MODEL]
    return {
        "gemini_flash_response": resp_big,
        "gemini_lite_response": resp_mini,
        "gemini_flash_latency": lat_big,
        "gemini_lite_latency": lat_mini,
        "gpt4o_cost_estimate": cost_estimate,
    }
    raise NotImplementedError("Implement compare_models")


# ---------------------------------------------------------------------------
# Task 4 — Streaming chatbot with conversation history
# ---------------------------------------------------------------------------
def streaming_chatbot() -> None:
    """
    Run an interactive streaming chatbot in the terminal.

    Behaviour:
        - Streams tokens from OpenAI as they arrive (print each chunk).
        - Maintains the last 3 conversation turns in history.
        - Typing 'quit' or 'exit' ends the loop.

    Hints:
        - Keep a list `history` of {"role": ..., "content": ...} dicts.
        - Use stream=True in client.chat.completions.create() and iterate:
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                print(delta, end="", flush=True)
        - After each turn, append the assistant reply to history.
        - Trim history to the last 3 turns: history = history[-3:]
    """
    # TODO: enter while-loop, read user input, stream response, maintain history
    history = []
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit"]:
            print("Exiting chatbot.")
            break
        history.append({"role": "user", "parts":[{'text': user_input}]})
        print("Bot: ", end="", flush=True)
        response = client.models.generate_content_stream(
            model=GEMINI_MODEL, 
            contents=history)
        full_response = ""
        for chunk in response:
            if chunk.text:
                print(chunk.text, end="", flush=True)
                full_response += chunk.text
        print('\n')

        history.append({"role": "model", "parts": [{"text": full_response}]})
        history = history[-6:]  # Keep last 3 turns (user+assistant)

    raise NotImplementedError("Implement streaming_chatbot")


# ---------------------------------------------------------------------------
# Bonus Task A — Retry with exponential backoff
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 0.1,
) -> Any:
    """
    Call fn(). If it raises an exception, retry up to max_retries times
    with exponential backoff (base_delay * 2^attempt).

    Args:
        fn:          Zero-argument callable to execute.
        max_retries: Maximum number of retry attempts.
        base_delay:  Initial delay in seconds before the first retry.

    Returns:    
        The return value of fn() on success.

    Raises:
        The last exception raised by fn() after all retries are exhausted.
    """
    # TODO: implement retry loop with exponential backoff
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_exception = e
            if attempt == max_retries:
                break
            delay = base_delay * (2 ** attempt)
            print(f"Attempt {attempt + 1} failed. Retrying in {delay:.2f} seconds...")
            time.sleep(delay)
    print("All retry attempts failed.")
    if last_exception:
        raise last_exception
    
    raise NotImplementedError("Implement retry_with_backoff")


# ---------------------------------------------------------------------------
# Bonus Task B — Batch compare
# ---------------------------------------------------------------------------
def batch_compare(prompts: list[str]) -> list[dict]:
    """
    Run compare_models on each prompt in the list.

    Args:
        prompts: List of prompt strings.

    Returns:
        List of dicts, each being the compare_models result with an extra
        key "prompt" containing the original prompt string.
    """
    # TODO: iterate over prompts, call compare_models, add "prompt" key
    results = []
    for prompt in prompts:
        try:
            result = retry_with_backoff(lambda: compare_models(prompt))
        except Exception as e:
            result = {
                "error": str(e)}
        result["prompt"] = prompt
        results.append(result)
    return results
    raise NotImplementedError("Implement batch_compare")


# ---------------------------------------------------------------------------
# Bonus Task C — Format comparison table
# ---------------------------------------------------------------------------
def format_comparison_table(results: list[dict]) -> str:
    """
    Format a list of compare_models results as a readable text table.

    Args:
        results: List of dicts as returned by batch_compare.

    Returns:
        A formatted string table with columns:
        Prompt | GPT-4o Response | Mini Response | GPT-4o Latency | Mini Latency

    Hint:
        Truncate long text to 40 characters for readability.
    """
    # TODO: build and return a formatted table string
    def truncate(text, max_length=40) -> str:
        if text is None:
            return "".ljust(max_length)
        text = str(text).replace("\n", " ").strip()
        if len(text) > max_length:
            return text[:max_length-3] + "..."
        return text.ljust(max_length)
    col_w = 40
    lat_w = 15
    header = (
        f"|{'Prompt'.ljust(col_w)}"
        f"|{'Flash Response'.ljust(col_w)}"
        f"|{'Lite Response'.ljust(col_w)}"
        f"|{'Flash Latency'.ljust(lat_w)}"
        f"|{'Lite Latency'.ljust(lat_w)}"
    )
    separator = "-" * len(header)
    table_lines = [separator, header, separator]
    for res in results:
        prompt_str = truncate(res.get("prompt", ""))
        if "error" in res:
            error_msg = f"ERROR: {res['error']}"
            table_lines.append(f"| {prompt_str} | {error_msg}")
            continue
        flash_resp = truncate(res.get("gemini_flash_response", ""))
        lite_resp = truncate(res.get("gemini_lite_response", ""))

        flash_lat = f"{res.get('gemini_flash_latency', 0.0):.2f}s".ljust(lat_w)
        lite_lat = f"{res.get('gemini_lite_latency', 0.0):.2f}s".ljust(lat_w)

        row = f"| {prompt_str} | {flash_resp} | {lite_resp} | {flash_lat} | {lite_lat} |"
        table_lines.append(row)
    table_lines.append(separator)
    return "\n".join(table_lines)
    raise NotImplementedError("Implement format_comparison_table")


# ---------------------------------------------------------------------------
# Entry point for manual testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_prompt = "Explain the difference between temperature and top_p in one sentence."
    print("=== Comparing models ===")
    result = compare_models(test_prompt)
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n=== Starting chatbot (type 'quit' to exit) ===")
    streaming_chatbot()
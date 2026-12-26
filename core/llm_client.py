from openai import OpenAI
import tiktoken


def chat_complete(model: str, temperature: float, messages: list,
                  max_tokens: int = 2048, timeout: int = 60, *, api_key: str):
    """Make a request with an explicitly supplied credential, never a shared default."""
    if not api_key or not api_key.strip():
        raise ValueError("An API key is required for this request")
    try:
        with OpenAI(api_key=api_key) as client:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        return resp.choices[0].message.content.strip()
    except Exception:
        # Provider errors can include credential fragments; never render or persist them.
        return "[错误详情] LLM 请求失败，请检查 API 密钥、额度和网络连接。"


def count_tokens(text:str, model_name:str="gpt-4o-mini")->int:
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text or ""))

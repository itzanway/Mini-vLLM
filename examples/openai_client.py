"""Talk to a running server with the official OpenAI client.

mini-vllm serve gpt2                # in another terminal
pip install openai
python examples/openai_client.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
model = client.models.list().data[0].id
print("Serving:", model)

stream = client.completions.create(
    model=model,
    prompt="The three laws of robotics are",
    max_tokens=64,
    temperature=0.7,
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].text, end="", flush=True)
print()

# Chat works when the served model has a chat template, e.g.
#   mini-vllm serve HuggingFaceTB/SmolLM2-135M-Instruct
try:
    chat = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Say hello in French."}],
        max_tokens=32,
    )
    print("chat:", chat.choices[0].message.content)
except Exception as exc:
    print("chat is not available for this model:", exc)

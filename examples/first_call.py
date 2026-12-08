from dotenv import load_dotenv
import anthropic

load_dotenv()  # reads the key from .env for this program only
client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=300,
    messages=[{"role": "user", "content": "Explain what a token is in 2 sentences."}],
)

print(response.content[0].text)
print("---")
print("Input tokens:", response.usage.input_tokens)
print("Output tokens:", response.usage.output_tokens)
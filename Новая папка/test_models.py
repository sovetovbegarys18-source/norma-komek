import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
c = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
print("base_url:", os.getenv("OPENAI_BASE_URL"))

for m in ["gemini-3.8-flash", "gemini-flash-latest", "gemini-3.5-flash"]:
    try:
        r = c.chat.completions.create(
            model=m, messages=[{"role": "user", "content": "привет"}])
        print("OK  ", m, "->", r.choices[0].message.content[:40])
    except Exception as e:
        print("FAIL", m, "->", getattr(e, "body", None) or e)
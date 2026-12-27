import time
from ollama import chat

RULES = """You simplify Arabic sentences into the key words needed for sign language.
Rules:
- Keep the original order and meaning.
- Write each word in its base form, without attached letters or pronouns.
- Remove only words that add no meaning.
- Never remove negation, numbers, time words, question words, names or words like لازم.
- Do not add new information.
- Reply with the words only, separated by the Arabic comma ،"""

EXAMPLES = [
    ("لازم تشرب الدواء بعد الأكل", "لازم، شرب، دواء، بعد، أكل"),
    ("لا أريد القهوة", "لا، أريد، قهوة"),
    ("وين المدرسة الجديدة؟", "وين، مدرسة، جديد"),
]

TESTS = [
    "لا تأكل قبل العملية",
    "هل عندك ألم في الرأس؟",
    "المريض لم يأكل اليوم",
    "عندي ثلاثة أولاد",
    "وين يوجعك؟",
    "لازم تسوي تحليل دم",
    "متى تبدأ الرحلة إلى جدة؟",
    "خذ حبة واحدة مرتين في اليوم",
]

messages = [{"role": "system", "content": RULES}]
for text, gloss in EXAMPLES:
    messages += [{"role": "user", "content": text},
                 {"role": "assistant", "content": gloss}]

with open("results.txt", "w", encoding="utf-8-sig") as f:
    for text in TESTS:
        start = time.time()
        reply = chat(model="qwen3.5:2b", think=False,
                     messages=messages + [{"role": "user", "content": text}],
                     options={"temperature": 0})
        f.write(f"{text}\n{reply.message.content.strip()}\n{time.time() - start:.2f} seconds\n\n")

print("Done. Open results.txt")

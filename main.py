import ollama
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'
vdb = []
with open("CUBE84FAQ.txt", "r", encoding="utf-8") as file:
    text = file.read()

ds = [
    chunk.strip()
    for chunk in text.split("--------------------------------------------------")
    if chunk.strip()
]

print(f"Loaded {len(ds)} chunks")

def chunkadd(chunk):
  embed = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
  vdb.append((chunk, embed))
for i, chunk in enumerate(ds):
  chunkadd(chunk)
  print(f'Added chunk {i+1}/{len(ds)} to the database')

def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)

def retrieve(query, top_n=5):
  query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
  similarities = []
  for chunk, embedding in vdb:
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((chunk, similarity))
  similarities.sort(key=lambda x: x[1], reverse=True)
  return similarities[:top_n]

def retrieve(query, top_n=5):
  query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
  similarities = []
  for chunk, embedding in vdb:
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((chunk, similarity))
  similarities.sort(key=lambda x: x[1], reverse=True)
  return similarities[:top_n]

while True:
    input_query = input("\nAsk me a question: ")

    retrieved_knowledge = retrieve(input_query)

    print("\nRetrieved knowledge:")
    for chunk, similarity in retrieved_knowledge:
        print(f" - (similarity: {similarity:.2f}) {chunk}")

    instruction_prompt = f"""
You are the Cube84 AI Assistant.

Answer the user's question ONLY using the information provided in the txt file, form sentences for the output instead of answering in one word.

If the answer is not contained in the provided information, reply:

"I couldn't find that information in the Cube84 knowledge base." or any other polite response instead of an error

Do not guess
Do not make up facts
Do not use outside knowledge

{'\n'.join([chunk for chunk, similarity in retrieved_knowledge])}
"""

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": input_query},
        ],
        stream=True,
    )

    print("\nChatbot response:")
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)

    print()

    again = input("\nWould you like to ask another question? (Y/N): ").strip().lower()

    if again != "y":
        print("Goodbye!")
        break
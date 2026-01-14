from pinecone import Pinecone
import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

client = OpenAI()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# query = input("Enter your query: ")
query = "What imaging procedures are approved for Myelopathy?"
response = client.embeddings.create(
    input=query,
    model="text-embedding-3-small"
)

# print(response.data[0].embedding)

prompt = """
You are an agent. You are given a set of relevant document results and a query. You must answer the query using the document results, make sure to cite your sources.
"""

index = pc.Index("unstructured-io-high-dims")
result = index.query(
    top_k=10,
    vector=response.data[0].embedding,
    namespace='default',
    include_metadata=True,
)
matches = ""
i = 1
for match in result.matches:
    record = match['metadata']
    matches += f"MATCH {i}, Page number: {record['page_number']}, Filename: {record['filename']}, Text: {record['text']}\n\n"
    i += 1


agent_response = client.responses.create(
    model="gpt-5.2",
    input=prompt + "\n\n" + matches + "\n\nUser query:" + query,
    reasoning={
        "effort": "none"
    }
)

print(agent_response.output_text)

# print(result)
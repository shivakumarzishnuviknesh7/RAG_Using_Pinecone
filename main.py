import os
from dotenv import load_dotenv
from pinecone import Pinecone


load_dotenv()  # <-- add this

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
print(pc.list_indexes())

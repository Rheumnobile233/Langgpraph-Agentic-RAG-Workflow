import bs4, requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from functools import lru_cache
import app.config as cfg

BLOG_URLS = [
   "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
   "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
   "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
]

def load_web_page(url: str, bs_kwargs: dict | None = None) -> list[Document]:
   response = requests.get(url, timeout = 20)
   response.raise_for_status()
   soup = bs4.BeautifulSoup(response.text, "html.parser", **(bs_kwargs or {}))
   return [Document(page_content = soup.get_text(), metadata = {"source": url})]

def load_documents() -> list[Document]:
   docs = [load_web_page(url) for url in BLOG_URLS]
   return [item for sublist in docs for item in sublist]

def split_documents(docs_list: list[Document]) -> list[Document]:
   text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=100, chunk_overlap=50)
   return text_splitter.split_documents(docs_list)


@lru_cache(maxsize=1)
def get_retriever():
   if not cfg.EMBEDDING_API_KEY:
      raise RuntimeError("缺少环境变量 EMBEDDING_API_KEY，请在 .env 中设置")
   embeddings = OpenAIEmbeddings(
      model = cfg.EMBEDDING_MODEL,
      openai_api_key = cfg.EMBEDDING_API_KEY,
      openai_api_base = cfg.EMBEDDING_BASE_URL,
      check_embedding_ctx_length = False
   )
   docs_list = load_documents()
   doc_splits = split_documents(docs_list)
   vectorstore = InMemoryVectorStore.from_documents(doc_splits, embeddings)
   return vectorstore.as_retriever()

# if __name__ == "__main__":
#    docs_list = load_documents()
#    # print(len(docs_list))
#    # print(docs_list[0].metadata["source"])
#    # print(docs_list[0].page_content[:100])
#    doc_splits = split_documents(docs_list)
#    # print(len(doc_splits))
#    # print(doc_splits[0].page_content[:100], doc_splits[0].metadata)
#    retriever = get_retriever()
#    results = retriever.invoke("types of reward hacking")
#    print(len(results))









import os

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DataLoader:

    def __init__(self, directory_path: str = "data"):

        self.directory_path = directory_path

        self.chunk_size = 800
        self.chunk_overlap = 150

    def load_documents(self):

        if not os.path.exists(self.directory_path):

            raise FileNotFoundError(
                f"Directory not found: {self.directory_path}"
            )

        loader = PyPDFDirectoryLoader(self.directory_path)

        documents = loader.load()

        if len(documents) == 0:

            raise ValueError(
                "No PDF documents found in the data directory."
            )

        return documents

    def split_documents(self, documents):

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        return text_splitter.split_documents(documents)

    def process_data(self):

        docs = self.load_documents()

        chunks = self.split_documents(docs)

        return chunks
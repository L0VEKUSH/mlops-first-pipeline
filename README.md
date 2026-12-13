
# ==========================================
# Q1: BIKE RENTAL DEMAND PREDICTION
# ==========================================

# 1. Import libraries
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("bike_demand_sample.csv")from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

# 2. Load and inspect dataset

print(data.head())
print(data.info())
print(data.isnull().sum())

# 3. Separate features and target
X = data.drop(columns=["demand_level"])
y = data["demand_level"]

# 4. Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns

# 5. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 6. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=21,
    stratify=y
)

# 7. Create complete ML pipeline
model_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(random_state=21))
])

# 8. Train the model
model_pipeline.fit(X_train, y_train)

# 9. Generate predictions
y_pred = model_pipeline.predict(X_test)

print("Predictions:", y_pred)

# 10. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# 11. Save complete pipeline
joblib.dump(model_pipeline, "bike_demand_pipeline.pkl")

print("Pipeline saved successfully!")

name: Currency Converter API - CI

on:
  push:
    branches: [main]

  pull_request:
    branches: [main]

permissions:
  contents: read
  packages: read

jobs:
  validate:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install dependencies
        run: |
          pip install -r requirements.txt

      - name: Run tests
        run: |
          pytest


# ==========================================
# Q3: UNIVERSITY POLICY ASSISTANT USING RAG
# ==========================================

import os
from langchain_community.document_loaders import (
    DirectoryLoader, TextLoader
)
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# 1. Load university policy documents
loader = DirectoryLoader(
    "knowledge_base/",
    glob="**/*.txt",
    loader_cls=TextLoader
)

policy_documents = loader.load()

# 2. Preserve source document names
for doc in policy_documents:
    doc.metadata["file_name"] = doc.metadata["source"]

# 3. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(policy_documents)

# 4. Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 5. Create FAISS vector index
policy_index = FAISS.from_documents(
    chunks,
    embeddings
)

# 6. Ask a question
student_question = (
    "Can I borrow a laptop from the university library?"
)

# 7. Retrieve relevant documents
matches = policy_index.similarity_search(
    student_question,
    k=3
)

# 8. Prepare retrieved context
retrieved_context = "\n\n".join(
    doc.page_content for doc in matches
)

# 9. Extract source document names
source_documents = list(set(
    doc.metadata["file_name"] for doc in matches
))

# 10. Create prompt
prompt = ChatPromptTemplate.from_template("""
Answer the student's question using only the
provided university policy context.

If the answer is not available in the context,
say that the policy documents do not provide
enough information.

Context:
{context}

Question:
{question}

Answer:
""")

# 11. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# 12. Generate answer
messages = prompt.format_messages(
    context=retrieved_context,
    question=student_question
)

response = llm.invoke(messages)

# 13. Display answer and sources
print("Answer:", response.content)
print("Sources:", source_documents)

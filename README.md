# Capstone Project: Fine-Tuning a T5 Model for Question Answering

This project is a complete machine learning pipeline that demonstrates the process of fine-tuning a `google/flan-t5-base` language model for a question-answering task.

## Overview

The script performs all the essential steps of a typical NLP project:

1.  **Data Loading:** Ingests a question-and-answer dataset from a CSV file.
2.  **Preprocessing:** Cleans the text data by handling missing values, removing stopwords using NLTK, and performing lemmatization to normalize the text.
3.  **Exploratory Data Analysis (EDA):** Generates visualizations using Matplotlib and Seaborn to understand the distribution of word counts and the most common tokens in both questions and answers.
4.  **Model Training:**
    *   Splits the data into training, validation, and test sets.
    *   Utilizes the Hugging Face `transformers` library to load the pre-trained `T5ForConditionalGeneration` model and its corresponding tokenizer.
    *   Prepares the dataset for the model by tokenizing the text and adding a prefix to the input.
    *   Fine-tunes the model on the custom dataset using the `Seq2SeqTrainer`.
5.  **Evaluation:** Computes the ROUGE metric to evaluate the performance of the fine-tuned model on the test set.

## Technologies Used

*   **Python**
*   **Hugging Face Transformers:** For loading and training the T5 model.
*   **Hugging Face Datasets:** For efficient data handling and tokenization.
*   **Hugging Face Evaluate:** For performance metrics (ROUGE).
*   **PyTorch:** As the backend deep learning framework.
*   **Pandas:** For data manipulation and loading the CSV.
*   **NLTK (Natural Language Toolkit):** For text preprocessing tasks like tokenization, stopword removal, and lemmatization.
*   **Scikit-learn:** For splitting the data into train/test sets.
*   **Matplotlib & Seaborn:** For data visualization.

## How to Run

1.  **Install dependencies:**
    ```bash
    pip install pandas matplotlib seaborn nltk scikit-learn datasets transformers evaluate torch
    ```
2.  **Download NLTK data:** The script will automatically download the necessary NLTK packages (`stopwords`, `punkt`, `wordnet`).
3.  **Update Data Path:** Ensure the path to `train.csv` in the script is correct for your environment.
4.  **Run the script:**
    ```bash
    python capstone.py
    ```

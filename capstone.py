#Import necessary libraries
import		os
		import	pandas	as pd
		import	matplotlib.pyplot as plt
		import	seaborn as sns
		import	nltk
		from		nltk.	corpus import stopwords
		from		nltk.	tokenize import word_tokenize
		from		nltk.	stem import WordNetLemmatizer
		from		collections import Counter
		import	string
		from		sklearn.model_selection import train_test_split
		from		datasets import Dataset, DatasetDict
		from		transformers import T5Tokenizer, T5ForConditionalGeneration, Seq2SeqTrainer,
		Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
		import	numpy	as np
		import	evaluate

#Set environment variables for M1 compatibility
		os.		environ  ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
#Enable CPU fallback if MPS isn't fully supported
os.environ["USE_MPS"] = "false"
#Disable MPS if issues persist

#Download NLTK resources if needed
nltk.
download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
#Load the dataset
df = pd.read_csv('/Users/prathikmakthala/Documents/capstone/train.csv')
#Update with the correct path if needed
df = df.head(1000)
#Remove the 'qtype' column if it exists
if 'qtype' in df.columns:
df.drop(columns =['qtype'], inplace = True)
#Step 1: Display Initial Dataset Information
	print("Initial Dataset Information After Removing 'qtype':\n")
	print(df.info())
#Step 2: Print the actual column names to understand the structure
	print("Columns in the dataset:\n", df.columns)
#Define column names
	question_column = 'Question'
#Replace with the actual question column name
	answer_column = 'Answer'
#Replace with the actual answer column name

#Step 3: Data Cleaning - Handle Missing Values and Empty Strings
	df_cleaned = df.dropna(subset =[question_column, answer_column])
	df_cleaned = df_cleaned[df_cleaned[question_column].str.strip() != ""]
	df_cleaned = df_cleaned[df_cleaned[answer_column].str.strip() != ""]
#Display cleaned dataset information
	print("\nCleaned Dataset Information:\n")
	print(df_cleaned.info())
#Step 4: Remove Stopwords and Lemmatize both 'question' and 'answer' columns
	stop_words = set(stopwords.words('english'))
	additional_stopwords = {"may", "many"}
#Add specific words to remove
stop_words.update(additional_stopwords)
lemmatizer = WordNetLemmatizer()
def remove_stopwords_and_lemmatize(text):
words = word_tokenize(text)
words =[
	lemmatizer.lemmatize(word.lower()) for word in words
	if word.lower() not in stop_words and word not in string.punctuation
]
	return ' '.join(words)
	df_cleaned[question_column] = df_cleaned[question_column].apply(remove_stopwords_and_lemmatize)
	df_cleaned[answer_column] = df_cleaned[answer_column].apply(remove_stopwords_and_lemmatize)
#Step 5: Display Dataset After Lemmatization
	print("\nDataset after Lemmatization:\n")
	print(df_cleaned.head())
#Step 6: Word Count Analysis After Lemmatization
df_cleaned['question_word_count'] = df_cleaned[question_column].apply(lambda x:len(word_tokenize(x)))
df_cleaned['answer_word_count'] = df_cleaned[answer_column].apply(lambda x:len(word_tokenize(x)))
#Step 7: Plot Word Count Distribution for Questions
	plt.figure(figsize = (10, 6))
	sns.histplot(df_cleaned['question_word_count'], kde = True, bins = 15, color = 'blue')
	plt.title("Word Count Distribution in Questions After Lemmatization")
	plt.xlabel("Word Count")
	plt.ylabel("Frequency")
	plt.grid(True)
	plt.show()
#Step 8: Plot Word Count Distribution for Answers
	plt.figure(figsize = (10, 6))
	sns.histplot(df_cleaned['answer_word_count'], kde = True, bins = 15, color = 'orange')
	plt.title("Word Count Distribution in Answers After Lemmatization")
	plt.xlabel("Word Count")
	plt.ylabel("Frequency")
	plt.grid(True)
	plt.show()
#Step 9: Tokenization and Common Token Analysis
	question_tokens = df_cleaned[question_column].apply(word_tokenize).sum()
	answer_tokens = df_cleaned[answer_column].apply(word_tokenize).sum()
#Count Token Frequencies
	question_token_counts = Counter(question_tokens)
	answer_token_counts = Counter(answer_tokens)
#Get the 20 Most Common Tokens for Questions and Answers
	common_question_tokens = question_token_counts.most_common(20)
	common_answer_tokens = answer_token_counts.most_common(20)
#Plot the Most Common Tokens in Questions
	plt.figure(figsize = (12, 6))
	plt.bar(*zip(*common_question_tokens), color = 'skyblue')
	plt.xlabel('Tokens')
	plt.ylabel('Frequency')
	plt.title('Top 20 Most Common Tokens in Questions (After Lemmatization)')
	plt.xticks(rotation = 45)
	plt.show()
#Plot the Most Common Tokens in Answers
	plt.figure(figsize = (12, 6))
	plt.bar(*zip(*common_answer_tokens), color = 'orange')
	plt.xlabel('Tokens')
	plt.ylabel('Frequency')
	plt.title('Top 20 Most Common Tokens in Answers (After Lemmatization)')
	plt.xticks(rotation = 45)
	plt.show()
#Step 10: Convert to HuggingFace Dataset for Model Training
	df_full_train, df_test = train_test_split(df_cleaned, test_size = 0.2, random_state = 56)
	df_train, df_val = train_test_split(df_full_train, test_size = 0.25, random_state = 56)
	train_dataset = Dataset.from_pandas(df_train)
	val_dataset = Dataset.from_pandas(df_val)
	test_dataset = Dataset.from_pandas(df_test)
	train_dataset = train_dataset.select(range(min(1000, len(train_dataset))))
	val_dataset = val_dataset.select(range(min(200, len(val_dataset))))
	test_dataset = test_dataset.select(range(min(200, len(test_dataset))))
	health_dataset_dict = DatasetDict(
					  {
'train':train_dataset,
'validation':val_dataset,
'test':test_dataset
})
#Load FLAN-T5 Model and Tokenizer
MODEL_NAME = "google/flan-t5-base"
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.decoder_start_token_id = tokenizer.eos_token_id

#Define Preprocessing for Model Input
prefix = "Please answer this question: "

def preprocess_function(examples):
inputs =[prefix + doc for doc in examples[question_column]]
	model_inputs = tokenizer(inputs, max_length = 128, truncation = True, padding = "max_length")
	labels = tokenizer(text_target = examples[answer_column], max_length = 128, truncation = True, padding = "max_length")
	model_inputs["labels"] = labels["input_ids"]
	return model_inputs

#Tokenize the Dataset
	tokenized_dataset = health_dataset_dict.map(preprocess_function, batched = True)
#Load Rouge Metric for Evaluation
	metric = evaluate.load("rouge")
def		compute_metrics(eval_preds):
		preds        , labels = eval_preds
		labels =	np.
where(labels != -100, labels, tokenizer.pad_token_id)
decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens = True)
decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens = True)
decoded_preds =["\n".join(nltk.sent_tokenize(pred.strip())) for pred in decoded_preds]
	decoded_labels =["\n".join(nltk.sent_tokenize(label.strip())) for label in decoded_labels]
		result = metric.compute(predictions = decoded_preds, references = decoded_labels, use_stemmer = True)
		return result

#Training Arguments
		training_args = Seq2SeqTrainingArguments(
						   output_dir = "./results",
					      evaluation_strategy = "epoch",
						       learning_rate = 2e-5,
					    per_device_train_batch_size = 2,
					     per_device_eval_batch_size = 2,
							 weight_decay = 0.01,
						       save_total_limit = 3,
						       num_train_epochs = 3,
						predict_with_generate = True
		)
		data_collator = DataCollatorForSeq2Seq(tokenizer, model = model)
		trainer = Seq2SeqTrainer(
					 model = model,
					 args = training_args,
				 train_dataset = tokenized_dataset["train"],
			     eval_dataset = tokenized_dataset["validation"],
					 tokenizer = tokenizer,
					 data_collator = data_collator,
					 compute_metrics = compute_metrics
		)
		trainer.train()
		results = trainer.evaluate()
		print("Evaluation results:", results)

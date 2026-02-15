import pandas as pd
import numpy as np
import wikipediaapi
import sys
import io

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

class NewsClassifierPro:
    """
    This is my custom news classifier for the Sports vs. Politics assignment.
    It handles everything from fetching live Wikipedia data to training 
    and comparing different machine learning models.
    """

    def __init__(self):
        # I chose TF-IDF because it helps highlight 'important' words like 
        # 'touchdown' or 'legislation' while ignoring common filler words.
        # I added ngram_range=(1, 2) to catch phrases like 'World Cup'.
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        # Setting up a variety of models to see which one handles text best.
        # LinearSVC is usually the powerhouse for text, but I'm testing others too.
        self.models = {
            "Naive_Bayes": MultinomialNB(),
            "Linear_SVM": LinearSVC(max_iter=2000, dual=False),
            "Logistic_Regression": LogisticRegression(solver='liblinear'),
            "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42)
        }

        self.best_model = None
        self.best_name = ""

    # ------------------------------------------------------------
    # STEP 1: GATHERING THE DATA
    # ------------------------------------------------------------
    def scrape_wikipedia_data(self, categories, pages_per_cat=15):
        """
        I'm using the Wikipedia API to build a high-quality dataset.
        Instead of just one entry per page, I'm breaking articles into 
        paragraphs to give the models more 'examples' to learn from.
        """
        print("--- [Step 1] Fetching live data from Wikipedia ---")

        # Pro tip: Always use a custom user agent to be a good 'web citizen'
        wiki = wikipediaapi.Wikipedia(
            user_agent="StudentProject_NewsClassifier/1.0",
            language='en'
        )

        dataset_list = []

        for label, cat_list in categories.items():
            # Making sure we don't exceed the page limit for our categories
            for topic in cat_list[:pages_per_cat]:
                page = wiki.page(topic)

                if page.exists():
                    # Break the page into paragraphs for a bigger training set
                    paragraphs = page.text.split("\n")

                    for para in paragraphs:
                        # Only keep paragraphs that are long enough to actually have context
                        if len(para) > 200:
                            dataset_list.append({
                                'text': para,
                                'label': label
                            })

        df = pd.DataFrame(dataset_list)

        print(f"Success! Built a dataset with {len(df)} unique text samples.")

        # Useful for my report: checking if the classes are balanced
        print("\nChecking balance (0=Sports, 1=Politics):")
        print(df['label'].value_counts())

        return df

    # ------------------------------------------------------------
    # STEP 2: TRAINING AND COMPARING MODELS
    # ------------------------------------------------------------
    def train_and_evaluate(self, df):
        """
        This is the brain of the project. I split the data to prevent 
        overfitting, transform text into numbers, and benchmark the models.
        """
        print("\n--- [Step 2] Engineering Features & Training Models ---")

        # Splitting data: 80% for training, 20% for the final exam (testing)
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'],
            df['label'],
            test_size=0.20,
            random_state=42,
            stratify=df['label'] # Keeps the ratio of Sports/Politics consistent
        )

        # Turning words into mathematical vectors
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        print(f"{'Model Type':<20} | {'Test Acc':<10} | {'CV Mean':<10}")
        print("-" * 55)

        highest_acc = 0

        for name, model in self.models.items():
            # Training the model
            model.fit(X_train_vec, y_train)

            # Measuring performance on the hold-out test set
            preds = model.predict(X_test_vec)
            acc = accuracy_score(y_test, preds)

            # Running Cross-Validation for extra reliability in my report
            cv_scores = cross_val_score(model, X_train_vec, y_train, cv=5)
            cv_mean = np.mean(cv_scores)

            print(f"{name:<20} | {acc:.2%} | {cv_mean:.2%}")

            # Saving the winner to use in the interactive mode later
            if acc > highest_acc:
                highest_acc = acc
                self.best_model = model
                self.best_name = name

        print(f"\n>> WINNING MODEL: {self.best_name} ({highest_acc:.2%})")

        print("\n--- [Step 3] Deep Dive: Best Model Performance ---")
        final_preds = self.best_model.predict(X_test_vec)

        # This report helps me see precision and recall for both classes
        print(classification_report(
            y_test,
            final_preds,
            target_names=['Sports', 'Politics']
        ))

        # Confusion matrix is great for seeing where the model gets confused
        print("\nConfusion Matrix (How many were misclassified?):")
        print(confusion_matrix(y_test, final_preds))

    # ------------------------------------------------------------
    # STEP 3: INTERACTIVE TESTING
    # ------------------------------------------------------------
    def predict_ui(self):
        """
        A simple loop so my professor can test the classifier 
        with any sentence they choose.
        """
        print("\n" + "="*50)
        print(f" SYSTEM READY (Powered by {self.best_name}) ")
        print(" Type a news snippet to classify or 'exit' to stop. ")
        print("="*50)

        while True:
            user_text = input("\nEnter News Text: ")

            if user_text.lower() in ['exit', 'quit']:
                print("Closing system. Goodbye!")
                break

            # Vectorizing the user's input before predicting
            vec = self.vectorizer.transform([user_text])
            prediction = self.best_model.predict(vec)[0]

            # Turning the 0/1 back into readable labels
            label = "⚽ SPORTS" if prediction == 0 else "⚖️ POLITICS"

            print(f"CLASSIFICATION: {label}")


# ------------------------------------------------------------
# RUNNING THE WHOLE PIPELINE
# ------------------------------------------------------------
if __name__ == "__main__":
    # These are the Wikipedia topics I chose to seed my training data
    wiki_topics = {
        0: ["Olympic Games", "FIFA World Cup", "NBA", "Cricket", "Tennis", "Formula 1", "Super Bowl", "Wimbledon"],
        1: ["Democracy", "Parliament", "United Nations", "General Election", "Public Policy", "Diplomacy", "Senate", "Constitution"]
    }

    # Initialize my engine
    engine = NewsClassifierPro()

    # Step 1: Scrape
    news_df = engine.scrape_wikipedia_data(wiki_topics)

    # Step 2: Train & Analyze
    engine.train_and_evaluate(news_df)

    # Step 3: Let the user play with it
    engine.predict_ui()

# ------------------------------------------------------------
# Storing the log in terminal for report
# ------------------------------------------------------------

output_filename = "classification_report.log"

# Store the original stdout to restore it later
original_stdout = sys.stdout

try:
    # Open the output file in write mode
    with open(output_filename, 'w') as f:
        # Redirect stdout to the file
        sys.stdout = f

        # Define wiki_topics, as it was originally inside the __main__ block
        wiki_topics = {
            0: ["Olympic Games", "FIFA World Cup", "NBA", "Cricket", "Tennis", "Formula 1", "Super Bowl", "Wimbledon"],
            1: ["Democracy", "Parliament", "United Nations", "General Election", "Public Policy", "Diplomacy", "Senate", "Constitution"]
        }

        # Instantiate the NewsClassifierPro class (assuming it's defined in the kernel from a previous cell)
        engine = NewsClassifierPro()

        # Step 1: Scrape data
        news_df = engine.scrape_wikipedia_data(wiki_topics)

        # Step 2: Train and evaluate models
        engine.train_and_evaluate(news_df)

        # Note: The `predict_ui()` method is interactive and requires user input.
        # It is skipped here to allow for automated logging to a file without interruption.
        # If you wish to capture interactive sessions, a different approach would be needed.

except Exception as e:
    # Ensure stdout is restored even if an error occurs
    sys.stdout = original_stdout
    print(f"An error occurred during execution: {e}")
finally:
    # Always restore stdout to the original console stream
    sys.stdout = original_stdout
    print(f"\nAll non-interactive script output has been successfully written to '{output_filename}'.")
    print("The interactive 'predict_ui' section was skipped for automated report generation.")

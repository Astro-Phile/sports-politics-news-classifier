<div align="center">

# 📰 Sports vs Politics News Classifier

Machine Learning based NLP project that classifies news text into **Sports** ⚽ or **Politics** ⚖️ using TF-IDF and multiple supervised learning models.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)
![Status](https://img.shields.io/badge/Project-Academic-success)

</div>

---

## ✨ Overview

This project demonstrates a complete end-to-end Natural Language Processing pipeline:

- Automated dataset generation from Wikipedia
- TF-IDF feature engineering with unigram + bigram support
- Benchmarking of multiple ML classifiers
- Cross-validation evaluation
- Interactive command-line predictions

The system automatically selects the best performing model after training.

---

## 🧠 Models Compared

- Multinomial Naive Bayes  
- Linear Support Vector Machine (Linear SVM)  
- Logistic Regression  
- Random Forest  

---

## 📊 Results

| Model | Test Accuracy | CV Mean |
|------|--------------|---------|
| Naive Bayes | 99.59% | 99.49% |
| Linear SVM | **100%** | **99.90%** |
| Logistic Regression | 100.00% | 99.49% |
| Random Forest | 100.00% | 99.19% |

🏆 **Best Model:** Linear SVM

Confusion Matrix:
[[136 0]
[ 0 110]]


---
## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOURUSERNAME/sports-politics-news-classifier.git
cd sports-politics-news-classifier
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python news_classifier.py
```

---

## 🧪 Example

Enter News Text: the match was exciting  
CLASSIFICATION: ⚽ SPORTS  

Enter News Text: parliament passed a new bill  
CLASSIFICATION: ⚖️ POLITICS  

---

## 🏗️ Project Structure

```
news_classifier.py
classification_report.log
requirements.txt
Report.pdf
README.md
```

<div align="center">
⭐ If you found this project useful, consider giving it a star!

</div> ```

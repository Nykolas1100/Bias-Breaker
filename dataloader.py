import pandas as pd
import numpy as np
import spacy
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer, util
from wordfreq import word_frequency
import language_tool_python
import torch

data = pd.read_csv("essays_with_freq.csv")

# # dataset analysis
# print(data['score'].value_counts().sort_index())
# print(data['sentence_count'].mean())
# print(len(data['score']))

# try to use GPU
device = "mps" if torch.backends.mps.is_available() else "cpu"

# download NLP models
nlp = spacy.load("en_core_web_sm")
bert = SentenceTransformer('all-MiniLM-L6-v2', device=device)
tool = language_tool_python.LanguageTool('en-US')

count = 0

# func for getting sentence counts
def sentence_count_spacy(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    if not isinstance(text, str):
        return 0
    doc = nlp(text)
    return len(list(doc.sents))

# func for getting word counts
def word_count_spacy(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(text)
    words = [token for token in doc if not token.is_space and not token.is_punct]
    return len(words)

# func for getting avg word length
def word_length(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(text)
    words = [token for token in doc if not token.is_space and not token.is_punct]
    
    if not words:
        return 0
    
    total_length = sum(len(token.text) for token in words)
    return total_length / len(words)

# func for getting valence using VADER
def valence(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    analyzer = SentimentIntensityAnalyzer()
    return (analyzer.polarity_scores(text)["compound"])

# func for counting adverb modifiers
def modifiers(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(text)
    modifiers = sum(1 for token in doc if token.dep_ == "advmod")
    return modifiers

# func for determining category of tense
def tense(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(text)
    tense = 0
    for token in doc:
        if token.pos_ == "VERB":
            # past tense
            if token.tag_ in ("VBD", "VBN"):
                tense -= 1
            # present tense
            elif token.tag_ in ("VBP", "VBZ"):
                tense += 1
    return tense

# func for calculating sentence coherence using BERT
def coherence(test):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(test)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    embeddings = bert.encode(sentences, convert_to_tensor=True)

    # calculate average cosine similarity between adjacent sentences
    coherence_scores = [util.cos_sim(embeddings[i], embeddings[i+1]) for i in range(len(embeddings)-1)]
    if len(coherence_scores) == 0:
        return 0
    
    avg_coherence = sum([score.item() for score in coherence_scores]) / len(coherence_scores)

    return avg_coherence

# func for counting grammatical and spelling mistakes using Python language tool
def grammar(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    matches = tool.check(text)
    return len(matches)

# func for calculating type/token ratio
def ttr(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    words = text.lower().split()
    types = set(words)
    return len(types) / len(words) if words else 0

# func for calculating average word frequency
def freq(text):
    # global count
    # count += 1
    # print("Current count: " + str(count))
    doc = nlp(text.lower())
    words = [token.text for token in doc if token.is_alpha]
    frequencies = [word_frequency(w, 'en', wordlist='large') for w in words]

    # invert frequency so that more rare words have larger values
    complexities = [(1 / f if f > 0 else 1e6) for f in frequencies]

    return sum(complexities) / len(complexities)

# func for predicting a single essay
def predict_format(text, mean, std):
    Xmat = []

    sentences = (sentence_count_spacy(text))
    words = (word_count_spacy(text))

    Xmat.append(sentence_count_spacy(text))
    Xmat.append(word_count_spacy(text))
    Xmat.append(valence(text))
    Xmat.append(modifiers(text))
    Xmat.append(tense(text))
    Xmat.append(coherence(text))
    Xmat.append(grammar(text))
    Xmat.append(np.where(sentences == 0, 0, words / sentences))
    Xmat.append(word_length(text))
    Xmat.append(ttr(text))
    Xmat.append(freq(text))

    Xmat = (Xmat - mean)/std

    return Xmat

# accuracy function
def accuracy(Y, Yhat):
    """
    Function for computing accuracy
    
    Y is a vector of the true labels and Yhat is a vector of estimated 0/1 labels
    """

    acc = 0
    for y, yhat in zip(Y, Yhat):

        if y == yhat: acc += 1

    return acc/len(Y) * 100

# alternate accuracy function
def accuracy_plus_minus_one(Y, Yhat):
    """
    Computes accuracy allowing predictions to be off by ±1.

    Y: vector of true labels (integers)
    Yhat: vector of predicted labels (integers)
    """

    acc = 0
    for y, yhat in zip(Y, Yhat):
        if abs(y - yhat) <= 1:
            acc += 1

    return acc / len(Y) * 100

# select features for model
Xmat = data.drop(columns=["essay_id", "score", "full_text", "word_count", "sentence_count", "modifiers"]).to_numpy()
feature_names = data.drop(columns=["essay_id", "score", "full_text", "word_count", "sentence_count", "modifiers"]).columns
# Xmat = data.drop(columns=["essay_id", "score", "full_text", "sentence_count", "word_count", "tense", "freq", "coherence", "grammar", "valence"]).to_numpy()
# feature_names = data.drop(columns=["essay_id", "score", "full_text", "sentence_count", "word_count", "tense", "freq", "coherence", "grammar", "valence"]).columns
# store test scores
Y = data["score"].to_numpy(dtype=int)

# # check values
# print(Xmat[0])
# print(Y[0])

# # Get sentence counts
# data["sentence_count"] = data["full_text"].apply(sentence_count_spacy)

# # Get word counts
# data["word_count"] = data["full_text"].apply(word_count_spacy)

# # Get valence scores
# data["valence"] = data["full_text"].apply(valence)

# # Count modifiers
# data["modifiers"] = data["full_text"].apply(modifiers)

# # Determine tense
# data["tense"] = data["full_text"].apply(tense)

# # Measure coherence
# data["coherence"] = data["full_text"].apply(coherence)

# # Count grammatical errors
# data["grammar"] = data["full_text"].apply(grammar)

# # Calculate average word length
# data["word_length"] = data["full_text"].apply(word_length)

# # Calculate lexicographic diversity
# data["ttr"] = data["full_text"].apply(ttr)

# # Calculate word frequency
# data["freq"] = data["full_text"].apply(freq)

# # Calculate sentence length
# data["sentence_length"] = np.where(
#     data["sentence_count"] == 0,
#     0,
#     data["word_count"] / data["sentence_count"]
# )

# # Save updated CSV
# data.to_csv("essays_with_.csv", index=False)

# split data into training, validation, and test sets
Xmat_train, Xmat_test, Y_train, Y_test = train_test_split(Xmat, Y, test_size=0.33, random_state=42)
Xmat_train, Xmat_val, Y_train, Y_val = train_test_split(Xmat_train, Y_train, test_size=0.33, random_state=42)

# standardize data
mean = np.mean(Xmat_train, axis=0)
std = np.std(Xmat_train, axis=0)
Xmat_train = (Xmat_train - mean)/std
Xmat_val = (Xmat_val - mean)/std
Xmat_test = (Xmat_test - mean)/std

# # decision tree model
# model = DecisionTreeClassifier(max_depth = 6, criterion = "entropy")
# model.fit(Xmat_train, Y_train)
# importances = model.feature_importances_
# for name, importance in zip(feature_names, importances):
#     print(f"{name}: {importance:.4f}")
# plot_tree(model, feature_names = feature_names, filled = True, fontsize = 9)
# plt.show()

# random forest model
model = RandomForestClassifier(n_estimators = 100, max_depth = 7)
model.fit(Xmat_train, Y_train)
importances = model.feature_importances_
for name, importance in zip(feature_names, importances):
    print(f"{name}: {importance:.4f}")

# # linear regression model
# model = LogisticRegression()
# model.fit(Xmat_train, Y_train)
# print(model.coef_)

# evaluation metrics
acc = accuracy(Y_train, model.predict(Xmat_train))
print(f"Training accuracy: {acc:.0f}%")
acc = accuracy(Y_val, model.predict(Xmat_val))
print(f"Validation accuracy: {acc:.0f}%")
# # NO PEEKING
# acc = accuracy(Y_test, model.predict(Xmat_test))
# print(f"Testing accuracy: {acc:.0f}%")

f1 = f1_score(Y_train, model.predict(Xmat_train), average='weighted')
print(f"Training f1: {f1 * 100:.0f}%")
f1 = f1_score(Y_val, model.predict(Xmat_val), average='weighted')
print(f"Validation f1: {f1 * 100:.0f}%")
# # NO PEEKING
# f1 = f1_score(Y_test, model.predict(Xmat_test), average='weighted')
# print(f"Testing f1: {f1 * 100:.0f}%")

# print("Training Report:\n", classification_report(Y_train, model.predict(Xmat_train)))
# print("Validation Report:\n", classification_report(Y_val, model.predict(Xmat_val)))
# # NO PEEKING
# print("Test Report:\n", classification_report(Y_test, model.predict(Xmat_test)))

# print("Test Accuracy Plus Minus One: ", accuracy_plus_minus_one(Y_test, model.predict(Xmat_test)))

# # calculate confusion matrix
# y_pred = model.predict(Xmat_test)
# ConfusionMatrixDisplay.from_predictions(Y_test, y_pred)
# plt.show()

# # visualize relation betwen variables
# param = 'freq'
# plt.scatter(data[param], data['score'])
# plt.xlabel(param)
# plt.ylabel('Score')
# plt.grid(True)
# plt.show()

paper = """I appreciate how you took this paper as an opportunity to reflect on your academic and career goals (even if prompted by a mental breakdown). I believe that it is very much in the spirit of both the book and the class to think about what we want out of our education and how that can serve our broader ambitions. However I disagree with your argument that, “[Deresiewicz] criticizes a system where kids are rewarded for their parent's success, instead of criticizing the true problem - entitlement” (5).
	I believe that entitlement is a key issue, and one that Deresiewicz addresses. Socially he describes “Ivy Retardation” as the inability of students at elite schools to interact with members outside of their bubble. Politically he describes leaders who make decisions that benefit themselves at the expense of others. Educationally he describes the significant advantages that the upper class have in college admissions, to the extent that, “less than half of high-scoring students from low-income families even enroll at four-year schools” (206). All of these are real issues that the upper class does not like to admit to, or has convinced themselves against being real at all.
The gravity of entitlement was made clear to me in the “your guide to the rankings” chapter. In terms of financial outcomes, Deresiewicz says, “A large and well-conducted survey found that for most individuals (lower-income students and students of color were exceptions), where you go has no effect on future earnings” (192). Yet still, applications flood the admissions offices at elite universities. A guarantee of wealth is an immense privilege. But it is not enough. Rather than worrying about financial success, privileged students (myself included) are entitled to decide where they go to college based on superficial factors such as prestige.
I fully agree that any parent should strive to give their children the best chance to lead a successful life, and I believe that Deresiewicz would too. I think the distinction to be made is when one’s ability to lead a successful life comes at the expense of another’s. In a cutthroat society where even extra-curricular activities are a competition, I am not surprised that its members are motivated to act in their best interests. The issue arises when such products of society end up running admissions offices or cutting government spending on education. The issue, I find, is narcissism. The cause is an education system that fails to teach empathy and, as a result, a society that fails to demand it.
	I also have some thoughts on your journey of reflection. I agree with your point that some people may want the academic, social, and monetary success that the current education system provides. Recent studies have shown that there is, in fact, a linear relationship between income and happiness (Killingsworth, Kahnemen, Mellers). However, that perceived happiness comes at a cost. As is evidenced by increasing rates of mental health disorders among students, not to mention your own mental breakdown, people seem miserable. This leads me to believe that this desire is externally imposed rather than intrinsic. Just as you have come to Williams to learn for the sake of learning, I urge you to consider a career that is itself a source of purpose rather than a means towards obtaining precursors to happiness."""

random = """I wish I grew up in the South and learned about country music earlier.
I just walked on the lamest window.
He reminds me of his brother.
She wants to be stronger, even if that means being meaner.
I have nowhere to go.
I will have a baby in the near future.
A ship appeared on the horizon.
Tom believes that Mary made a mistake when she sold her father's Stradivarius.
She was my wife.
I just walked on the furriest lawn.
The laptop became warm.
My turtle can be opinionated.
Tokyo is bigger than Rome.
This is the biggest party I've ever been to.
There used to be a pine tree in front of my house.
Sue was her favorite classmate.
She felt sad for no real reason.
Dont be silly, you're going to the game!
He wanted to get the cheese so badly.
How big you are!"""

example = """Cell phones have gone from a sought-after luxury to a daily necessity. While these devices provide convenient access to the outside world, they can be problematic for educators. High school teachers can tell children in their classes to put their phones away, but should professors have the same control over grown men and women? The key is to create cell phone usage policies that limit distractions without hindering student rights.

The primary argument supporting cell phone control in the classroom is the fact that phones can be distracting. Not only do cell phones distract instructors, but they may also distract students trying to pay attention to the lecture. This is the same effect as a moviegoer looking at his phone in a theater. Even if the phone makes no noise, the light from the screen is enough to catch someone’s attention.

Arguments against cell phone control typically focus on safety concerns. Should a crisis occurs in the classroom, students should have their phones on hand to make a call. If a student has a child, he or she may need a phone in case of a medical emergency. If the student is on call for work, he or she will need access to a phone. The list of exception-worthy scenarios is endless.

The best solution is to create cell phone usage rules that allow devices to be accessible without disturbing other students’ educational opportunities. Students should be permitted to keep their phones in their bags, pockets, or other belongings as long as the phones are on silent in class. Vibrate settings may be permitted if the instructor does not believe it will distract him or her, since the noise of the vibration may not be noticeable in a large classroom. If a student needs to answer the phone during an emergency, he or she can step out of the classroom to do so. This setup would give the students and the instructor peace of mind.

Cell phone restrictions in classrooms should also include specific disciplinary actions for breaking the rules. If a student is caught using the phone in class, he or she should be excused for the rest of the day. Professors should refrain from physically taking possession of a student’s phone because of liability conflicts. If the phone is damaged while in the professor’s possession, the school or the instructor could be held responsible for the repairs. It is safer to ask the student to leave the classroom than it is to take the phone away completely.

Each school, professor and student body is different. Colleges must adapt their rules and discipline efforts to reflect the current needs of their students. Eliminating cell phones in college classrooms is an overstretch, but there are ways to balance students’ rights and instructors’ rights. With the right amount of control and flexibility, colleges can create a pleasant learning environment with maximum safety and minimal interruptions."""

# # make a prediction for a given essay
# prediction = model.predict(predict_format(example, mean, std).reshape(1, -1))
# print(prediction)
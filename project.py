Importing Libraries

import random
import nltk
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
import json
import pickle
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout
from keras.optimizers import SGD
import tensorflow as tf


Loading Data

words = []
classes = []
documents = []
ignore_letters = ['!', '?', ',', '.']
intents_file = open('intents.json').read()
intents = json.loads(intents_file)


Preprocessing Data

for intent in intents['intents']:
    for pattern in intent['patterns']:
        word = nltk.word_tokenize(pattern)
        words.extend(word)
        documents.append((word, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_letters]
words = sorted(list(set(words)))
classes = sorted(list(set(classes)))


Creating Training Data

training = []
output_empty = [0] * len(classes)
for doc in documents:
    bag = []
    word_patterns = doc[0]
    word_patterns = [lemmatizer.lemmatize(word.lower()) for word in word_patterns]
    for word in words:
        if word in word_patterns:
            bag.append(1)
        else:
            bag.append(0)
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append([bag, output_row])
random.shuffle(training)
training = np.array(training)
train_x = list(training[:, 0])
train_y = list(training[:, 1])


Building the Model

model = Sequential()
model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(train_y[0]), activation='softmax'))
sgd = SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
hist = model.fit(np.array(train_x), np.array(train_y), epochs=200, batch_size=5, verbose=1)


Saving the Model

model.save('chatbot_model.h5', hist)


Using the Model

from keras.models import load_model
model = load_model('chatbot_model.h5')
def bag_of_words(s, words):
    bag = [0]*len(words)
    s_words = nltk.word_tokenize(s)
    s_words = [lemmatizer.lemmatize(word.lower()) for word in s_words]
    for se in s_words:
        for i,w in enumerate(words):
            if w == se: 
                bag[i] = 1
    return np.array(bag)
def chat():
    print("Start talking with the bot (type quit to stop)!")
    while True:
        inp = input("You: ")
        if inp.lower() == "quit":
            break
        results = model.predict(np.array([bag_of_words(inp, words)]))
        results_index = np.argmax(results)
        tag = classes[results_index]
        for tg in intents["intents"]:
            if tg['tag'] == tag:
                responses = tg['responses']
        print(random.choice(responses))
chat()


This code creates a simple chatbot that uses natural language processing (NLP) to understand user input and respond accordingly.

Please note that you'll need to have the following dependencies installed:

- nltk
- keras
- tensorflow
- numpy
- json
- pickle

Also, make sure to download the required NLTK data using nltk.download('wordnet') and nltk.download('punkt').
[1:01 PM, 9/3/2025] Dk_Official: need the educational ai assistant coding in python file step by step
Here's a step-by-step guide to creating an educational AI assistant in Python:

Step 1: Install Required Libraries
Create a new Python file, e.g., assistant.py, and add the following code:


import nltk
from nltk.stem import WordNetLemmatizer
import numpy as np
import tflearn
import tensorflow as tf
import random
import json
import pickle


Install the required libraries using pip:


bash
pip install nltk tflearn tensorflow json pickle


Step 2: Download NLTK Data
Add the following code to download the required NLTK data:


nltk.download('wordnet')
nltk.download('punkt')


Step 3: Load Intents JSON File
Create a new JSON file, e.g., intents.json, and add the following data:


{
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["Hi", "Hey", "Hello"],
            "responses": ["Hi there!", "Hey!", "Hello!"]
        },
        {
            "tag": "goodbye",
            "patterns": ["Bye", "See you later"],
            "responses": ["See you later!", "Have a great day!"]
        }
    ]
}


Add the following code to load the intents JSON file:


with open("intents.json") as file:
    data = json.load(file)


Step 4: Preprocess Data
Add the following code to preprocess the data:


words = []
labels = []
docs_x = []
docs_y = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        wrds = nltk.word_tokenize(pattern)
        words.extend(wrds)
        docs_x.append(wrds)
        docs_y.append(intent["tag"])

        if intent["tag"] not in labels:
            labels.append(intent["tag"])

words = [stemmer.lemmatize(w.lower()) for w in words if w != "?"]
words = sorted(list(set(words)))

labels = sorted(labels)

training = []
output_empty = [0] * len(labels)

for x, doc in enumerate(docs_x):
    bag = []

    wrds = [stemmer.lemmatize(w.lower()) for w in doc]

    for w in words:
        if w in wrds:
            bag.append(1)
        else:
            bag.append(0)

    output_row = list(output_empty)
    output_row[labels.index(docs_y[x])] = 1

    training.append([bag, output_row])

random.shuffle(training)
training = np.array(training)

train_x = list(training[:,0])
train_y = list(training[:,1])


Step 5: Build Neural Network Model
Add the following code to build the neural network model:


tf.compat.v1.reset_default_graph()

net = tflearn.input_data(shape=[None, len(train_x[0])])
net = tflearn.fully_connected(net, 8)
net = tflearn.fully_connected(net, 8)
net = tflearn.fully_connected(net, len(train_y[0]), activation="softmax")
net = tflearn.regression(net)

model = tflearn.DNN(net)

model.fit(train_x, train_y, n_epoch=1000, batch_size=8, show_metric=True)
model.save("model.tflearn")


Step 6: Create Chat Function
Add the following code to create the chat function:


def bag_of_words(s, words):
    bag = [0]*len(words)

    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.lemmatize(word.lower()) for word in s_words]

    for se in s_words:
        for i,w in enumerate(words):
            if w == se: 
                bag[i] = 1
            
    return np.array(bag)

def chat():
    print("Start talking with the bot (type quit to stop)!")
    while True:
        inp = input("You: ")
        if inp.lower() == "quit":
            break

        results = model.predict(np.array([bag_of_words(inp, words)]))
        results_index = np.argmax(results)
        tag = labels[results_index]

        for tg in data["intents"]:
            if tg['tag'] == tag:
                responses = tg['responses']

        print(random.choice(responses))

chat()